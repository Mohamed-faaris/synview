#![forbid(unsafe_code)]

use image::imageops::FilterType;
use rune::tok::type_;
use rune::{
    AppSpec, Color, Cx, El, FileDialogOptions, Pixels, ScrollSpec, Tx, Waker, col, el, row, text,
};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, TryRecvError},
};
use std::thread;
use walkdir::WalkDir;

fn local_code_twin() -> PathBuf {
    std::env::var_os("LOCAL_CODE_TWIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."))
                .join("local-code-twin")
        })
}

fn segtest_dir() -> PathBuf {
    local_code_twin().join("seg-test")
}
const BG: u32 = 0x0B1020;
const SIDEBAR: u32 = 0x10192B;
const PANEL: u32 = 0x151F33;
const PANEL_ALT: u32 = 0x1B2941;
const BORDER: u32 = 0x293A55;
const FG: u32 = 0xE8EEF8;
const MUTED: u32 = 0x91A3BD;
const BLUE: u32 = 0x5AA9FF;
const TEAL: u32 = 0x50D6B0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Overview,
    Datasets,
    Models,
    Experiments,
    Compare,
    Reports,
}
impl Default for Page {
    fn default() -> Self {
        Self::Overview
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompareMode {
    DatasetDataset,
    ModelDataset,
    ModelModel,
}
impl Default for CompareMode {
    fn default() -> Self {
        Self::ModelDataset
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Sample {
    path: String,
    relative_path: String,
    width: u32,
    height: u32,
    bytes: u64,
    annotations: usize,
}

#[derive(Clone, Serialize, Deserialize)]
struct Dataset {
    id: String,
    name: String,
    root: String,
    sample_count: usize,
    annotated_count: usize,
    annotation_count: usize,
    class_count: usize,
    manifest_hash: String,
    samples: Vec<Sample>,
}

enum IndexMessage {
    Progress { scanned: usize, total: usize },
    Finished(Result<Dataset, String>),
}

struct State {
    page: Page,
    compare_mode: CompareMode,
    datasets: Vec<Dataset>,
    selected_dataset: usize,
    compare_dataset_b: usize,
    selected_sample: usize,
    sample_page: usize,
    preview: Option<Pixels>,
    selected_config: Option<PathBuf>,
    predictions_file: Option<PathBuf>,
    status: String,
    result: String,
    running: Option<Child>,
    run_log: Option<PathBuf>,
    configs: Vec<PathBuf>,
    index_receiver: Option<Receiver<IndexMessage>>,
    index_cancel: Option<Arc<AtomicBool>>,
    index_progress: String,
    run_progress: String,
    waker: Option<Waker>,
    run_monitor_stop: Option<Arc<AtomicBool>>,
}

impl Default for State {
    fn default() -> Self {
        let _ = fs::create_dir_all(workspace_dir());
        let mut state = Self {
            page: match std::env::var("SYNVIEW_CAPTURE_PAGE").as_deref() {
                Ok("datasets") => Page::Datasets,
                Ok("models") => Page::Models,
                Ok("experiments") => Page::Experiments,
                Ok("compare") => Page::Compare,
                Ok("reports") => Page::Reports,
                _ => Page::Overview,
            },
            compare_mode: CompareMode::ModelDataset,
            datasets: Vec::new(),
            selected_dataset: 0,
            compare_dataset_b: 0,
            selected_sample: 0,
            sample_page: 0,
            preview: None,
            selected_config: None,
            predictions_file: std::env::var_os("SYNVIEW_PREDICTIONS_FILE").map(PathBuf::from),
            status: "Ready".into(),
            result: String::new(),
            running: None,
            run_log: None,
            configs: Vec::new(),
            index_receiver: None,
            index_cancel: None,
            index_progress: String::new(),
            run_progress: "No experiment progress yet".into(),
            waker: None,
            run_monitor_stop: None,
        };
        state.configs = discover_configs();
        state.datasets = load_saved_datasets();
        if !state.datasets.is_empty() {
            state.preview_selected();
        }
        state
    }
}

fn workspace_dir() -> PathBuf {
    local_code_twin().join("synview/workspace")
}
fn database_path() -> PathBuf {
    workspace_dir().join("workspace.sqlite")
}
fn logs_dir() -> PathBuf {
    workspace_dir().join("logs")
}
fn reports_dir() -> PathBuf {
    workspace_dir().join("reports")
}

fn db() -> Option<Connection> {
    let _ = fs::create_dir_all(workspace_dir());
    let conn = Connection::open(database_path()).ok()?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS datasets (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, root TEXT NOT NULL UNIQUE,
        added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );",
    )
    .ok()?;
    Some(conn)
}

fn load_saved_datasets() -> Vec<Dataset> {
    let Some(conn) = db() else {
        return Vec::new();
    };
    let mut stmt = match conn.prepare("SELECT root FROM datasets ORDER BY added_at DESC") {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let roots = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect::<Vec<_>>();
    roots
        .iter()
        .filter_map(|p| scan_dataset(Path::new(p)).ok())
        .collect()
}

fn save_dataset(dataset: &Dataset) {
    if let Some(conn) = db() {
        let _ = conn.execute(
            "INSERT INTO datasets(id,name,root) VALUES(?1,?2,?3)
             ON CONFLICT(root) DO UPDATE SET name=excluded.name,id=excluded.id",
            params![dataset.id, dataset.name, dataset.root],
        );
    }
}

fn discover_configs() -> Vec<PathBuf> {
    let root = segtest_dir().join("configs");
    let mut files = fs::read_dir(root)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|x| x.to_str()), Some("yaml" | "yml")))
        .collect::<Vec<_>>();
    files.sort();
    files
}

fn is_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|v| v.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "jpg" | "jpeg" | "png" | "bmp" | "tif" | "tiff" | "webp"
    )
}

fn yolo_label_path(root: &Path, relative: &Path) -> PathBuf {
    let mut rel = relative.to_path_buf();
    if rel
        .components()
        .next()
        .is_some_and(|c| c.as_os_str() == "images")
    {
        rel = rel.strip_prefix("images").unwrap_or(&rel).to_path_buf();
    }
    rel.set_extension("txt");
    root.join("labels").join(rel)
}

fn count_lines(path: &Path) -> usize {
    fs::read_to_string(path)
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}

fn hash_text(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

fn coco_annotation_counts(root: &Path) -> (HashMap<String, usize>, usize) {
    let mut counts = HashMap::new();
    let mut classes = 0usize;
    let mut candidates = fs::read_dir(root)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect::<Vec<_>>();
    let annotation_dir = root.join("annotations");
    if let Ok(entries) = fs::read_dir(annotation_dir) {
        candidates.extend(
            entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "json")),
        );
    }
    for path in candidates {
        let Ok(source) = fs::read_to_string(path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&source) else {
            continue;
        };
        let (Some(images), Some(annotations), Some(categories)) = (
            value.get("images").and_then(|v| v.as_array()),
            value.get("annotations").and_then(|v| v.as_array()),
            value.get("categories").and_then(|v| v.as_array()),
        ) else {
            continue;
        };
        let mut image_names = HashMap::new();
        for image in images {
            if let (Some(id), Some(name)) = (
                image.get("id").and_then(|v| v.as_i64()),
                image.get("file_name").and_then(|v| v.as_str()),
            ) {
                image_names.insert(id, name.to_string());
            }
        }
        for annotation in annotations {
            if let Some(id) = annotation.get("image_id").and_then(|v| v.as_i64()) {
                if let Some(name) = image_names.get(&id) {
                    *counts.entry(name.clone()).or_insert(0) += 1;
                }
            }
        }
        classes = classes.max(categories.len());
        break;
    }
    (counts, classes)
}

fn scan_dataset(root: &Path) -> Result<Dataset, String> {
    scan_dataset_cancellable(root, None, None)
}

fn scan_dataset_cancellable(
    root: &Path,
    cancel: Option<&AtomicBool>,
    progress: Option<&mpsc::Sender<IndexMessage>>,
) -> Result<Dataset, String> {
    let root = root
        .canonicalize()
        .map_err(|e| format!("Cannot open dataset: {e}"))?;
    if !root.is_dir() {
        return Err("Dataset path must be a directory.".into());
    }
    let mut paths = WalkDir::new(&root)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .filter(|p| is_image(p))
        .collect::<Vec<_>>();
    paths.sort();
    if paths.is_empty() {
        return Err("No supported images found in this folder.".into());
    }
    let (coco_counts, coco_classes) = coco_annotation_counts(&root);
    let mut samples = Vec::with_capacity(paths.len());
    let mut manifest = String::new();
    let mut annotated_count = 0usize;
    let mut annotation_count = 0usize;
    let total = paths.len();
    for (index, path) in paths.into_iter().enumerate() {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err("Dataset indexing cancelled".into());
        }
        let rel = path.strip_prefix(&root).unwrap_or(&path).to_path_buf();
        let (width, height) = image::image_dimensions(&path)
            .map_err(|e| format!("Unreadable image {}: {e}", path.display()))?;
        let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let label_path = yolo_label_path(&root, &rel);
        let yolo_count = count_lines(&label_path);
        let count = if label_path.is_file() {
            yolo_count
        } else {
            coco_counts
                .get(&rel.to_string_lossy().to_string())
                .copied()
                .or_else(|| {
                    coco_counts
                        .get(
                            &rel.file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .to_string(),
                        )
                        .copied()
                })
                .unwrap_or(0)
        };
        if count > 0 {
            annotated_count += 1;
            annotation_count += count;
        }
        manifest.push_str(&format!("{}:{}:{}\n", rel.display(), bytes, count));
        samples.push(Sample {
            path: path.to_string_lossy().to_string(),
            relative_path: rel.to_string_lossy().to_string(),
            width,
            height,
            bytes,
            annotations: count,
        });
        if let Some(sender) = progress {
            let _ = sender.send(IndexMessage::Progress {
                scanned: index + 1,
                total,
            });
        }
    }
    let id = hash_text(&format!("{}:{}", root.display(), manifest));
    let name = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Dataset")
        .to_string();
    let class_count = find_class_count(&root).max(coco_classes);
    Ok(Dataset {
        id,
        name,
        root: root.to_string_lossy().to_string(),
        sample_count: samples.len(),
        annotated_count,
        annotation_count,
        class_count,
        manifest_hash: hash_text(&manifest),
        samples,
    })
}

fn find_class_count(root: &Path) -> usize {
    let mut files = vec![root.join("data.yaml"), root.join("data.yml")];
    if let Ok(entries) = fs::read_dir(root) {
        files.extend(
            entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| matches!(p.extension().and_then(|x| x.to_str()), Some("yaml" | "yml"))),
        );
    }
    for path in files {
        if let Ok(source) = fs::read_to_string(path) {
            if let Ok(value) = serde_yaml::from_str::<serde_yaml::Value>(&source) {
                if let Some(names) = value.get("names") {
                    if let Some(seq) = names.as_sequence() {
                        return seq.len();
                    }
                    if let Some(map) = names.as_mapping() {
                        return map.len();
                    }
                }
            }
        }
    }
    0
}

fn draw_box(image: &mut image::RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 4]) {
    let (width, height) = image.dimensions();
    let left = x0.clamp(0, width.saturating_sub(1) as i32) as u32;
    let right = x1.clamp(0, width.saturating_sub(1) as i32) as u32;
    let top = y0.clamp(0, height.saturating_sub(1) as i32) as u32;
    let bottom = y1.clamp(0, height.saturating_sub(1) as i32) as u32;
    if right <= left || bottom <= top {
        return;
    }
    for thickness in 0..2u32 {
        for x in left..=right {
            for y in [
                top.saturating_add(thickness),
                bottom.saturating_sub(thickness),
            ] {
                if y < height {
                    image.put_pixel(x, y, image::Rgba(color));
                }
            }
        }
        for y in top..=bottom {
            for x in [
                left.saturating_add(thickness),
                right.saturating_sub(thickness),
            ] {
                if x < width {
                    image.put_pixel(x, y, image::Rgba(color));
                }
            }
        }
    }
}

fn draw_polygon_fill(
    image: &mut image::RgbaImage,
    points: &[(i32, i32)],
    color: [u8; 3],
    alpha: f32,
) {
    if points.len() < 3 {
        return;
    }
    let (width, height) = image.dimensions();
    let min_y = points
        .iter()
        .map(|p| p.1)
        .min()
        .unwrap_or(0)
        .clamp(0, height as i32 - 1);
    let max_y = points
        .iter()
        .map(|p| p.1)
        .max()
        .unwrap_or(0)
        .clamp(0, height as i32 - 1);
    let a = alpha.clamp(0.0, 1.0);
    for y in min_y..=max_y {
        let scan = y as f32 + 0.5;
        let mut intersections = Vec::new();
        for index in 0..points.len() {
            let (x1, y1) = points[index];
            let (x2, y2) = points[(index + 1) % points.len()];
            if (y1 as f32 <= scan && y2 as f32 > scan) || (y2 as f32 <= scan && y1 as f32 > scan) {
                let x = x1 as f32 + (scan - y1 as f32) * (x2 - x1) as f32 / (y2 - y1) as f32;
                intersections.push(x as i32);
            }
        }
        intersections.sort_unstable();
        for pair in intersections.chunks_exact(2) {
            let left = pair[0].clamp(0, width as i32 - 1);
            let right = pair[1].clamp(0, width as i32 - 1);
            for x in left..=right {
                let pixel = image.get_pixel_mut(x as u32, y as u32);
                for channel in 0..3 {
                    pixel[channel] =
                        (pixel[channel] as f32 * (1.0 - a) + color[channel] as f32 * a) as u8;
                }
            }
        }
    }
}

fn decode_coco_rle(counts: &str) -> Vec<u32> {
    let bytes = counts.as_bytes();
    let mut runs = Vec::new();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let mut value: i64 = 0;
        let mut shift = 0u32;
        let mut more = true;
        let mut code = 0u8;
        while more && cursor < bytes.len() {
            code = bytes[cursor].saturating_sub(48);
            cursor += 1;
            value |= ((code & 0x1f) as i64) << shift;
            more = code & 0x20 != 0;
            shift += 5;
        }
        if code & 0x10 != 0 {
            value |= (!0i64) << shift;
        }
        if runs.len() > 2 {
            value += runs[runs.len() - 2] as i64;
        }
        runs.push(value.max(0) as u32);
    }
    runs
}

fn draw_coco_rle(
    image: &mut image::RgbaImage,
    size: (u32, u32),
    counts: &str,
    color: [u8; 3],
    alpha: f32,
) {
    let (mask_h, mask_w) = size;
    if mask_h == 0 || mask_w == 0 {
        return;
    }
    let runs = decode_coco_rle(counts);
    let (out_w, out_h) = image.dimensions();
    let a = alpha.clamp(0.0, 1.0);
    let mut offset = 0usize;
    let mut foreground = false;
    for run in runs {
        if foreground {
            for index in offset..offset.saturating_add(run as usize) {
                let x = (index / mask_h as usize) as u32;
                let y = (index % mask_h as usize) as u32;
                if x >= mask_w {
                    continue;
                }
                let ox = ((x as f32 / mask_w as f32) * out_w as f32) as u32;
                let oy = ((y as f32 / mask_h as f32) * out_h as f32) as u32;
                if ox < out_w && oy < out_h {
                    let pixel = image.get_pixel_mut(ox, oy);
                    for channel in 0..3 {
                        pixel[channel] =
                            (pixel[channel] as f32 * (1.0 - a) + color[channel] as f32 * a) as u8;
                    }
                }
            }
        }
        offset = offset.saturating_add(run as usize);
        foreground = !foreground;
    }
}

impl State {
    fn add_dataset(&mut self, path: PathBuf) {
        if self.index_receiver.is_some() {
            self.status = "A dataset indexing job is already running".into();
            return;
        }
        let (sender, receiver) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let worker_path = path.clone();
        thread::spawn(move || {
            let result =
                scan_dataset_cancellable(&worker_path, Some(&worker_cancel), Some(&sender));
            let _ = sender.send(IndexMessage::Finished(result));
        });
        self.index_receiver = Some(receiver);
        self.index_cancel = Some(cancel);
        self.index_progress = format!("Starting index: {}", path.display());
        self.status = "Dataset indexing in background".into();
        self.page = Page::Datasets;
    }

    fn cancel_index(&mut self) {
        if let Some(cancel) = &self.index_cancel {
            cancel.store(true, Ordering::Relaxed);
            self.status = "Cancelling dataset indexing…".into();
        }
    }

    fn poll_index(&mut self) {
        let Some(receiver) = self.index_receiver.as_ref() else {
            return;
        };
        loop {
            match receiver.try_recv() {
                Ok(IndexMessage::Progress { scanned, total }) => {
                    self.index_progress = format!("Indexing images: {scanned}/{total}");
                }
                Ok(IndexMessage::Finished(result)) => {
                    self.index_receiver = None;
                    self.index_cancel = None;
                    match result {
                        Ok(dataset) => {
                            save_dataset(&dataset);
                            if let Some(i) =
                                self.datasets.iter().position(|d| d.root == dataset.root)
                            {
                                self.datasets[i] = dataset;
                                self.selected_dataset = i;
                            } else {
                                self.datasets.insert(0, dataset);
                                self.selected_dataset = 0;
                            }
                            self.selected_sample = 0;
                            self.sample_page = 0;
                            self.preview_selected();
                            self.status = "Dataset indexed".into();
                            self.index_progress = "Index complete".into();
                        }
                        Err(error) => {
                            self.status = error.clone();
                            self.index_progress = error;
                        }
                    }
                    return;
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.index_receiver = None;
                    self.index_cancel = None;
                    self.status = "Dataset indexing worker disconnected".into();
                    return;
                }
            }
        }
    }

    fn preview_selected(&mut self) {
        self.preview = None;
        let Some(sample) = self
            .datasets
            .get(self.selected_dataset)
            .and_then(|d| d.samples.get(self.selected_sample))
        else {
            return;
        };
        if let Ok(image) = image::open(&sample.path) {
            let original_width = image.width().max(1);
            let original_height = image.height().max(1);
            let mut rgba = image.resize(900, 620, FilterType::Triangle).to_rgba8();
            let (w, h) = rgba.dimensions();
            let sx = w as f32 / original_width as f32;
            let sy = h as f32 / original_height as f32;
            let dataset_root = self.datasets[self.selected_dataset].root.clone();
            let label = yolo_label_path(Path::new(&dataset_root), Path::new(&sample.relative_path));
            if let Ok(contents) = fs::read_to_string(label) {
                for line in contents.lines() {
                    let values = line
                        .split_whitespace()
                        .filter_map(|v| v.parse::<f32>().ok())
                        .collect::<Vec<_>>();
                    if values.len() >= 7 && values.len() % 2 == 1 {
                        let points = values[1..]
                            .chunks_exact(2)
                            .map(|p| {
                                (
                                    (p[0] * original_width as f32 * sx) as i32,
                                    (p[1] * original_height as f32 * sy) as i32,
                                )
                            })
                            .collect::<Vec<_>>();
                        draw_polygon_fill(&mut rgba, &points, [65, 220, 145], 0.34);
                    } else if values.len() >= 5 {
                        let (cx, cy, bw, bh) = (values[1], values[2], values[3], values[4]);
                        let x0 = ((cx - bw / 2.0) * original_width as f32 * sx) as i32;
                        let y0 = ((cy - bh / 2.0) * original_height as f32 * sy) as i32;
                        let x1 = ((cx + bw / 2.0) * original_width as f32 * sx) as i32;
                        let y1 = ((cy + bh / 2.0) * original_height as f32 * sy) as i32;
                        draw_box(&mut rgba, x0, y0, x1, y1, [65, 220, 145, 255]);
                    }
                }
            }
            let coco_candidates = [
                Path::new(&dataset_root).join("annotations/instances_val.json"),
                Path::new(&dataset_root).join("annotations/instances.json"),
                Path::new(&dataset_root).join("instances_val.json"),
                Path::new(&dataset_root).join("instances.json"),
            ];
            for annotation_file in coco_candidates {
                let Ok(source) = fs::read_to_string(annotation_file) else {
                    continue;
                };
                let Ok(coco) = serde_json::from_str::<serde_json::Value>(&source) else {
                    continue;
                };
                let Some(images) = coco.get("images").and_then(|v| v.as_array()) else {
                    continue;
                };
                let image_id = images
                    .iter()
                    .find(|item| {
                        item.get("file_name")
                            .and_then(|v| v.as_str())
                            .is_some_and(|name| {
                                Path::new(name).file_name()
                                    == Path::new(&sample.relative_path).file_name()
                            })
                    })
                    .and_then(|item| item.get("id"))
                    .cloned();
                let Some(image_id) = image_id else {
                    continue;
                };
                if let Some(annotations) = coco.get("annotations").and_then(|v| v.as_array()) {
                    for annotation in annotations
                        .iter()
                        .filter(|item| item.get("image_id") == Some(&image_id))
                    {
                        if let Some(rle) = annotation.get("segmentation") {
                            if let (Some(counts), Some(size)) = (
                                rle.get("counts").and_then(|v| v.as_str()),
                                rle.get("size").and_then(|v| v.as_array()),
                            ) {
                                if size.len() == 2 {
                                    draw_coco_rle(
                                        &mut rgba,
                                        (
                                            size[0].as_u64().unwrap_or(0) as u32,
                                            size[1].as_u64().unwrap_or(0) as u32,
                                        ),
                                        counts,
                                        [65, 220, 145],
                                        0.34,
                                    );
                                }
                            }
                        }
                    }
                }
                break;
            }
            if let Some(predictions) = self.predictions_file.as_ref() {
                if let Ok(source) = fs::read_to_string(predictions) {
                    if let Ok(records) = serde_json::from_str::<serde_json::Value>(&source) {
                        let records = records
                            .as_array()
                            .or_else(|| records.get("predictions").and_then(|v| v.as_array()));
                        if let Some(records) = records {
                            for record in records {
                                let image_path = record
                                    .get("image")
                                    .or_else(|| record.get("image_path"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("");
                                if Path::new(image_path).canonicalize().ok()
                                    != Path::new(&sample.path).canonicalize().ok()
                                {
                                    continue;
                                }
                                if let Some(detections) =
                                    record.get("detections").and_then(|v| v.as_array())
                                {
                                    for detection in detections {
                                        if let Some(rle) = detection.get("mask_rle") {
                                            if let (Some(counts), Some(size)) = (
                                                rle.get("counts").and_then(|v| v.as_str()),
                                                rle.get("size").and_then(|v| v.as_array()),
                                            ) {
                                                if size.len() == 2 {
                                                    draw_coco_rle(
                                                        &mut rgba,
                                                        (
                                                            size[0].as_u64().unwrap_or(0) as u32,
                                                            size[1].as_u64().unwrap_or(0) as u32,
                                                        ),
                                                        counts,
                                                        [90, 169, 255],
                                                        0.38,
                                                    );
                                                }
                                            }
                                        }
                                        if let Some(polygons) = detection
                                            .get("mask_polygons")
                                            .and_then(|v| v.as_array())
                                        {
                                            for polygon in polygons {
                                                if let Some(points) = polygon.as_array() {
                                                    let points = points
                                                        .iter()
                                                        .filter_map(|point| {
                                                            let pair = point.as_array()?;
                                                            if pair.len() != 2 {
                                                                return None;
                                                            }
                                                            Some((
                                                                (pair[0].as_f64()? as f32 * sx)
                                                                    as i32,
                                                                (pair[1].as_f64()? as f32 * sy)
                                                                    as i32,
                                                            ))
                                                        })
                                                        .collect::<Vec<_>>();
                                                    draw_polygon_fill(
                                                        &mut rgba,
                                                        &points,
                                                        [90, 169, 255],
                                                        0.38,
                                                    );
                                                }
                                            }
                                        }
                                        let bbox = detection
                                            .get("bbox_xyxy")
                                            .or_else(|| detection.get("bbox"))
                                            .and_then(|v| v.as_array());
                                        if let Some(b) = bbox.filter(|b| b.len() == 4) {
                                            let coords = b
                                                .iter()
                                                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                                                .collect::<Vec<_>>();
                                            draw_box(
                                                &mut rgba,
                                                (coords[0] * sx) as i32,
                                                (coords[1] * sy) as i32,
                                                (coords[2] * sx) as i32,
                                                (coords[3] * sy) as i32,
                                                [90, 169, 255, 255],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            self.preview = Some(Pixels::from_rgba(w, h, rgba.into_raw()));
        }
    }

    fn cancel_run(&mut self) {
        if let Some(stop) = &self.run_monitor_stop {
            stop.store(true, Ordering::Relaxed);
        }
        if let Some(mut child) = self.running.take() {
            match child.kill() {
                Ok(()) => {
                    let _ = child.wait();
                    self.status = "Experiment cancelled".into();
                }
                Err(error) => {
                    self.status = format!("Could not cancel experiment: {error}");
                    self.running = Some(child);
                }
            }
        } else {
            self.status = "No active experiment to cancel".into();
        }
    }

    fn refresh_run(&mut self) {
        if let Some(path) = self.run_log.as_ref() {
            if let Ok(contents) = fs::read_to_string(path) {
                if let Some(line) = contents
                    .lines()
                    .rev()
                    .find(|line| line.starts_with("PROGRESS "))
                {
                    self.run_progress = line.trim_start_matches("PROGRESS ").replace(' ', " · ");
                }
            }
        }
        let result = match self.running.as_mut() {
            Some(child) => child.try_wait(),
            None => return,
        };
        match result {
            Ok(Some(code)) => {
                self.status = if code.success() {
                    "Experiment finished".into()
                } else {
                    format!("Experiment failed ({code})")
                };
                self.running.take();
                if let Some(stop) = &self.run_monitor_stop {
                    stop.store(true, Ordering::Relaxed);
                }
                if code.success() {
                    if let Some(path) = latest_predictions() {
                        self.predictions_file = Some(path.clone());
                        self.result = format!("Latest SegTest predictions: {}", path.display());
                    }
                }
            }
            Ok(None) => self.status = "Experiment is still running".into(),
            Err(e) => self.status = format!("Cannot read process status: {e}"),
        }
    }

    fn start_model_run(&mut self) {
        self.start_segtest_command("run");
    }

    fn start_model_comparison(&mut self) {
        self.start_segtest_command("compare");
    }

    fn start_segtest_command(&mut self, subcommand: &str) {
        let Some(config) = self.selected_config.clone() else {
            self.status = "Select a SegTest YAML config first".into();
            return;
        };
        let _ = fs::create_dir_all(logs_dir());
        let log_path = logs_dir().join(format!("segtest-{}.log", timestamp()));
        let Ok(log) = File::create(&log_path) else {
            self.status = "Cannot create experiment log".into();
            return;
        };
        let stderr = match log.try_clone() {
            Ok(v) => v,
            Err(e) => {
                self.status = e.to_string();
                return;
            }
        };
        let segtest = segtest_dir();
        let venv_python = segtest.join(".venv/bin/python");
        let python = if venv_python.exists() {
            venv_python
        } else {
            PathBuf::from("python3")
        };
        match Command::new(python)
            .current_dir(&segtest)
            .env("PYTHONPATH", segtest.join("src"))
            .args(["-m", "segtest.cli", subcommand, "--config"])
            .arg(&config)
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(stderr))
            .spawn()
        {
            Ok(child) => {
                self.status = format!("Started SegTest {subcommand} (PID {})", child.id());
                self.run_log = Some(log_path.clone());
                self.run_progress = "Waiting for model load".into();
                self.running = Some(child);
                let stop = Arc::new(AtomicBool::new(false));
                self.run_monitor_stop = Some(Arc::clone(&stop));
                let wake = self.waker.clone();
                thread::spawn(move || {
                    let mut last_size = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        let size = fs::metadata(&log_path)
                            .map(|metadata| metadata.len())
                            .unwrap_or(0);
                        if size != last_size {
                            last_size = size;
                            if let Some(wake) = &wake {
                                wake();
                            }
                        }
                        thread::sleep(std::time::Duration::from_millis(150));
                    }
                });
                self.page = Page::Experiments;
            }
            Err(e) => self.status = format!("Could not start SegTest: {e}"),
        }
    }
}

fn latest_predictions() -> Option<PathBuf> {
    WalkDir::new(segtest_dir().join("runs"))
        .max_depth(4)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_file() && entry.file_name() == "predictions.json")
        .filter_map(|entry| {
            let modified = entry.metadata().ok()?.modified().ok()?;
            Some((modified, entry.path().to_path_buf()))
        })
        .max_by_key(|(modified, _)| *modified)
        .map(|(_, path)| path)
}

fn timestamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .to_string()
}

fn nav_button(label: &'static str, page: Page, active: bool, key: &'static str) -> El {
    el().key(key)
        .w_full()
        .h(42.0)
        .radius(8.0)
        .padding(10.0)
        .fill(Color::srgb(if active { PANEL_ALT } else { SIDEBAR }))
        .child(text(label).color(Color::srgb(if active { FG } else { MUTED })))
        .on_press(move |s: &mut State, _: &mut Tx| s.page = page)
}

fn action_button(
    label: impl Into<String>,
    key: impl Into<String>,
    color: u32,
    action: impl Fn(&mut State, &mut Tx) + Send + Sync + 'static,
) -> El {
    el().key(key.into())
        .h(38.0)
        .padding(10.0)
        .radius(8.0)
        .fill(Color::srgb(color))
        .child(text(label.into()).color(Color::srgb(FG)))
        .on_press(action)
}

fn metric_card(label: &str, value: String, detail: &str) -> El {
    col()
        .w(210.0)
        .h(112.0)
        .padding(14.0)
        .gap(7.0)
        .radius(10.0)
        .fill(Color::srgb(PANEL))
        .child(text(label).color(Color::srgb(MUTED)))
        .child(text(value).font(type_::TITLE).color(Color::srgb(FG)))
        .child(text(detail).color(Color::srgb(MUTED)))
}

fn page_title(title: &str, subtitle: &str) -> El {
    col()
        .gap(5.0)
        .child(text(title).font(type_::TITLE).color(Color::srgb(FG)))
        .child(text(subtitle).color(Color::srgb(MUTED)))
}

fn add_dataset_action(_s: &mut State, tx: &mut Tx) {
    tx.open_folder(
        FileDialogOptions {
            title: "Add dataset folder".into(),
            ..Default::default()
        },
        |s: &mut State, result, _| {
            if let Ok(Some(path)) = result {
                s.add_dataset(path);
            }
        },
    );
}

fn overview(s: &State) -> El {
    let images: usize = s.datasets.iter().map(|d| d.sample_count).sum();
    let labelled: usize = s.datasets.iter().map(|d| d.annotated_count).sum();
    let mut recent = col().gap(8.0);
    for d in s.datasets.iter().take(5) {
        recent = recent.child(
            row()
                .w_full()
                .padding(12.0)
                .radius(8.0)
                .fill(Color::srgb(PANEL))
                .child(
                    col()
                        .grow(1.0)
                        .child(text(d.name.clone()).color(Color::srgb(FG)))
                        .child(text(d.root.clone()).color(Color::srgb(MUTED))),
                )
                .child(text(format!("{} images", d.sample_count)).color(Color::srgb(TEAL))),
        );
    }
    col()
        .w_full()
        .gap(18.0)
        .child(page_title(
            "Overview",
            "Your computer-vision evaluation workspace",
        ))
        .child(
            row()
                .gap(12.0)
                .child(metric_card(
                    "Datasets",
                    s.datasets.len().to_string(),
                    "Indexed in workspace",
                ))
                .child(metric_card(
                    "Images",
                    images.to_string(),
                    "Across imported datasets",
                ))
                .child(metric_card(
                    "Labelled images",
                    labelled.to_string(),
                    "YOLO labels detected",
                ))
                .child(metric_card(
                    "Model configs",
                    s.configs.len().to_string(),
                    "SegTest YAML configs",
                )),
        )
        .child(
            row()
                .gap(10.0)
                .child(action_button(
                    "Add dataset",
                    "overview-add",
                    BLUE,
                    add_dataset_action,
                ))
                .child(action_button(
                    "Open dataset browser",
                    "overview-browse",
                    PANEL_ALT,
                    |s, _| s.page = Page::Datasets,
                ))
                .child(action_button(
                    "Compare models",
                    "overview-compare",
                    PANEL_ALT,
                    |s, _| s.page = Page::Compare,
                )),
        )
        .child(
            col()
                .gap(10.0)
                .child(
                    text("Recent datasets")
                        .font(type_::TITLE)
                        .color(Color::srgb(FG)),
                )
                .child(recent),
        )
}

fn datasets_page(s: &State) -> El {
    let mut list = col().w(300.0).gap(8.0).scroll(ScrollSpec::default());
    for (i, d) in s.datasets.iter().enumerate() {
        let selected = i == s.selected_dataset;
        list = list.child(
            el().key(format!("dataset-{i}"))
                .w_full()
                .padding(11.0)
                .radius(8.0)
                .fill(Color::srgb(if selected { PANEL_ALT } else { PANEL }))
                .child(
                    col()
                        .gap(4.0)
                        .child(text(d.name.clone()).color(Color::srgb(FG)))
                        .child(
                            text(format!(
                                "{} images · {} labelled",
                                d.sample_count, d.annotated_count
                            ))
                            .color(Color::srgb(MUTED)),
                        ),
                )
                .on_press(move |s: &mut State, _: &mut Tx| {
                    s.selected_dataset = i;
                    s.selected_sample = 0;
                    s.preview_selected();
                }),
        );
    }
    let mut samples = col().gap(6.0).scroll(ScrollSpec::default());
    if let Some(d) = s.datasets.get(s.selected_dataset) {
        let page_start = s.sample_page * 60;
        for (i, sample) in d.samples.iter().enumerate().skip(page_start).take(60) {
            let selected = i == s.selected_sample;
            let name = Path::new(&sample.relative_path)
                .file_name()
                .and_then(|x| x.to_str())
                .unwrap_or(&sample.relative_path)
                .to_string();
            samples = samples.child(
                el().key(format!("sample-{i}"))
                    .w_full()
                    .padding(8.0)
                    .radius(7.0)
                    .fill(Color::srgb(if selected { PANEL_ALT } else { PANEL }))
                    .child(
                        row()
                            .gap(10.0)
                            .child(text(format!("{:04}", i + 1)).color(Color::srgb(BLUE)))
                            .child(
                                col()
                                    .grow(1.0)
                                    .gap(3.0)
                                    .child(text(name).color(Color::srgb(FG)))
                                    .child(
                                        text(format!(
                                            "{}×{} · {} annotations",
                                            sample.width, sample.height, sample.annotations
                                        ))
                                        .color(Color::srgb(MUTED)),
                                    ),
                            ),
                    )
                    .on_press(move |s: &mut State, _: &mut Tx| {
                        s.selected_sample = i;
                        s.preview_selected();
                    }),
            );
        }
    }
    let details = if let Some(sample) = s
        .datasets
        .get(s.selected_dataset)
        .and_then(|d| d.samples.get(s.selected_sample))
    {
        col()
            .gap(6.0)
            .child(text(sample.relative_path.clone()).color(Color::srgb(FG)))
            .child(
                text(format!(
                    "{} × {} · {} bytes · {} annotations",
                    sample.width, sample.height, sample.bytes, sample.annotations
                ))
                .color(Color::srgb(MUTED)),
            )
    } else {
        col().child(text("Select a sample").color(Color::srgb(MUTED)))
    };
    let preview = if let Some(px) = s.preview.as_ref() {
        el().w(600.0)
            .h(390.0)
            .radius(10.0)
            .fill(Color::srgb(PANEL))
            .pixels(px)
    } else {
        el().w(600.0)
            .h(390.0)
            .radius(10.0)
            .fill(Color::srgb(PANEL))
            .child(text("Select an image to inspect").color(Color::srgb(MUTED)))
    };
    let mut right = col().grow(1.0).gap(12.0);
    if let Some(d) = s.datasets.get(s.selected_dataset) {
        right = right.child(
            row()
                .gap(10.0)
                .child(metric_card(
                    "Images",
                    d.sample_count.to_string(),
                    "Dataset samples",
                ))
                .child(metric_card(
                    "Labelled",
                    d.annotated_count.to_string(),
                    "YOLO labels found",
                ))
                .child(metric_card(
                    "Instances",
                    d.annotation_count.to_string(),
                    "Parsed label rows",
                ))
                .child(metric_card(
                    "Classes",
                    d.class_count.to_string(),
                    "From data.yaml",
                )),
        );
    }
    right = right
        .child(preview)
        .child(
            row()
                .gap(14.0)
                .child(text("■ Ground truth").color(Color::srgb(TEAL)))
                .child(text("■ Model prediction").color(Color::srgb(BLUE))),
        )
        .child(details);
    col()
        .w_full()
        .gap(14.0)
        .child(
            row()
                .w_full()
                .child(
                    page_title("Datasets", "Import, browse, and inspect the source dataset")
                        .grow(1.0),
                )
                .child(action_button(
                    "＋ Add dataset",
                    "dataset-add",
                    BLUE,
                    add_dataset_action,
                )),
        )
        .child(
            row()
                .gap(10.0)
                .child(text(s.index_progress.clone()).color(Color::srgb(TEAL)))
                .child(action_button(
                    "Refresh indexing",
                    "index-refresh",
                    PANEL_ALT,
                    |s, _| s.poll_index(),
                ))
                .child(action_button(
                    "Cancel indexing",
                    "index-cancel",
                    0x9B4654,
                    |s, _| s.cancel_index(),
                )),
        )
        .child(
            row()
                .w_full()
                .h(650.0)
                .gap(12.0)
                .child(
                    col()
                        .w(300.0)
                        .h_full()
                        .gap(8.0)
                        .child(text("DATASETS").color(Color::srgb(MUTED)))
                        .child(list),
                )
                .child(
                    col()
                        .w(300.0)
                        .h_full()
                        .gap(8.0)
                        .child(
                            text(format!(
                                "SAMPLES · PAGE {} / {}",
                                s.sample_page + 1,
                                s.datasets
                                    .get(s.selected_dataset)
                                    .map(|d| d.samples.len().div_ceil(60).max(1))
                                    .unwrap_or(1)
                            ))
                            .color(Color::srgb(MUTED)),
                        )
                        .child(
                            row()
                                .gap(6.0)
                                .child(action_button(
                                    "Previous",
                                    "samples-prev",
                                    PANEL_ALT,
                                    |s, _| {
                                        s.sample_page = s.sample_page.saturating_sub(1);
                                        s.selected_sample = s.sample_page * 60;
                                        s.preview_selected();
                                    },
                                ))
                                .child(action_button("Next", "samples-next", PANEL_ALT, |s, _| {
                                    let pages = s
                                        .datasets
                                        .get(s.selected_dataset)
                                        .map(|d| d.samples.len().div_ceil(60))
                                        .unwrap_or(1);
                                    if s.sample_page + 1 < pages {
                                        s.sample_page += 1;
                                        s.selected_sample = s.sample_page * 60;
                                        s.preview_selected();
                                    }
                                })),
                        )
                        .child(samples),
                )
                .child(right),
        )
}

fn models_page(s: &State) -> El {
    let mut configs = col().gap(8.0);
    for (i, path) in s.configs.iter().enumerate() {
        let selected = s.selected_config.as_ref() == Some(path);
        let p = path.clone();
        configs = configs.child(
            el().key(format!("config-{i}"))
                .w_full()
                .padding(12.0)
                .radius(8.0)
                .fill(Color::srgb(if selected { PANEL_ALT } else { PANEL }))
                .child(
                    text(
                        path.file_name()
                            .and_then(|x| x.to_str())
                            .unwrap_or("config.yaml")
                            .to_string(),
                    )
                    .color(Color::srgb(FG)),
                )
                .on_press(move |s: &mut State, _: &mut Tx| s.selected_config = Some(p.clone())),
        );
    }
    col()
        .w_full()
        .gap(16.0)
        .child(page_title(
            "Models",
            "Use existing SegTest adapters and experiment configurations",
        ))
        .child(
            row()
                .gap(10.0)
                .child(action_button(
                    "Choose YAML config",
                    "model-config",
                    BLUE,
                    |_s, tx| {
                        tx.open_file(
                            FileDialogOptions {
                                title: "Select SegTest YAML config".into(),
                                ..Default::default()
                            },
                            |s: &mut State, result, _| {
                                if let Ok(Some(path)) = result {
                                    s.selected_config = Some(path);
                                }
                            },
                        );
                    },
                ))
                .child(action_button(
                    "Run inference",
                    "model-infer",
                    PANEL_ALT,
                    |s, _| s.start_model_run(),
                ))
                .child(action_button(
                    "Run model comparison",
                    "model-run",
                    TEAL,
                    |s, _| s.start_model_comparison(),
                )),
        )
        .child(
            text(format!(
                "Selected: {}",
                s.selected_config
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "none".into())
            ))
            .color(Color::srgb(MUTED)),
        )
        .child(
            text("Available configs")
                .font(type_::TITLE)
                .color(Color::srgb(FG)),
        )
        .child(configs)
}

fn experiments_page(s: &State) -> El {
    let log = s
        .run_log
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "No log created yet".into());
    let log_tail = s
        .run_log
        .as_ref()
        .and_then(|p| fs::read_to_string(p).ok())
        .map(|content| {
            content
                .lines()
                .rev()
                .take(24)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_else(|| "No experiment output yet".into());
    col()
        .w_full()
        .gap(14.0)
        .child(page_title(
            "Experiments",
            "Run status, output logs, and reproducible artifacts",
        ))
        .child(
            el().w_full()
                .padding(16.0)
                .radius(10.0)
                .fill(Color::srgb(PANEL))
                .child(
                    col()
                        .gap(8.0)
                        .child(text("CURRENT JOB").color(Color::srgb(MUTED)))
                        .child(
                            text(s.status.clone())
                                .font(type_::TITLE)
                                .color(Color::srgb(FG)),
                        )
                        .child(text(format!("Log: {log}")).color(Color::srgb(MUTED)))
                        .child(
                            text(format!("PROGRESS · {}", s.run_progress)).color(Color::srgb(TEAL)),
                        ),
                ),
        )
        .child(
            row()
                .gap(10.0)
                .child(action_button(
                    "Refresh live progress",
                    "run-refresh",
                    BLUE,
                    |s, _| s.refresh_run(),
                ))
                .child(action_button(
                    "Cancel experiment",
                    "run-cancel",
                    0x9B4654,
                    |s, _| s.cancel_run(),
                ))
                .child(action_button(
                    "Open model configs",
                    "run-models",
                    PANEL_ALT,
                    |s, _| s.page = Page::Models,
                )),
        )
        .child(text("LIVE LOG · LAST 24 LINES").color(Color::srgb(MUTED)))
        .child(
            el().w_full()
                .padding(12.0)
                .radius(8.0)
                .fill(Color::srgb(0x080D18))
                .child(text(log_tail).color(Color::srgb(FG))),
        )
}

fn compare_page(s: &State) -> El {
    let modes = row()
        .gap(8.0)
        .child(action_button(
            "Dataset ↔ Dataset",
            "mode-dataset",
            if s.compare_mode == CompareMode::DatasetDataset {
                BLUE
            } else {
                PANEL_ALT
            },
            |s, _| s.compare_mode = CompareMode::DatasetDataset,
        ))
        .child(action_button(
            "Model ↔ Dataset",
            "mode-eval",
            if s.compare_mode == CompareMode::ModelDataset {
                BLUE
            } else {
                PANEL_ALT
            },
            |s, _| s.compare_mode = CompareMode::ModelDataset,
        ))
        .child(action_button(
            "Model ↔ Model",
            "mode-model",
            if s.compare_mode == CompareMode::ModelModel {
                BLUE
            } else {
                PANEL_ALT
            },
            |s, _| s.compare_mode = CompareMode::ModelModel,
        ));
    let body = match s.compare_mode {
        CompareMode::DatasetDataset => {
            let mut choices = col().gap(7.0);
            for (i,d) in s.datasets.iter().enumerate() {
                let name = d.name.clone();
                choices = choices.child(el().key(format!("dataset-b-{i}")).w_full().padding(8.0).radius(7.0)
                    .fill(Color::srgb(if i==s.compare_dataset_b { PANEL_ALT } else { PANEL }))
                    .child(text(format!("{}  {}", if i==s.compare_dataset_b { "●" } else { "○" }, name)).color(Color::srgb(FG)))
                    .on_press(move |s: &mut State, _: &mut Tx| s.compare_dataset_b=i));
            }
            col().gap(10.0).child(text("Choose dataset B (dataset A is selected in Datasets)").color(Color::srgb(FG)))
                .child(choices).child(action_button("Compare datasets", "compare-datasets", TEAL, |s,_| {
                    if s.datasets.len()<2 { s.result="Import at least two datasets.".into(); return; }
                    let a=s.selected_dataset.min(s.datasets.len()-1); let b=s.compare_dataset_b.min(s.datasets.len()-1);
                    if a==b { s.result="Choose two different datasets.".into(); return; }
                    s.result=compare_datasets(&s.datasets[a],&s.datasets[b]);
                }))
        }
        CompareMode::ModelDataset => col().gap(12.0)
            .child(text("Evaluate predictions against dataset ground truth").color(Color::srgb(FG)))
            .child(text("Select a dataset in Datasets, then choose a SegTest predictions.json file. Precision, recall and F1 require compatible annotations.").color(Color::srgb(MUTED)))
            .child(text(format!("Dataset: {}",s.datasets.get(s.selected_dataset).map(|d|d.name.as_str()).unwrap_or("none"))).color(Color::srgb(FG)))
            .child(text(format!("Predictions: {}",s.predictions_file.as_ref().map(|p|p.display().to_string()).unwrap_or_else(||"not selected".into()))).color(Color::srgb(MUTED)))
            .child(action_button("Choose predictions.json","eval-predictions",BLUE,|_s,tx|{
                tx.open_file(FileDialogOptions{title:"Select SegTest predictions.json".into(),..Default::default()},
                    |s:&mut State,result,_| if let Ok(Some(path))=result {s.predictions_file=Some(path);});
            }))
            .child(action_button("Evaluate against dataset","eval-run",TEAL,|s,_|{
                let Some(d)=s.datasets.get(s.selected_dataset) else {s.result="Import a dataset first.".into();return;};
                let Some(p)=s.predictions_file.clone() else {s.result="Choose predictions.json first.".into();return;};
                s.result=evaluate_predictions(&d.root,&p);
            })),
        CompareMode::ModelModel => col().gap(12.0)
            .child(text("Compare model checkpoints on the same sample set").color(Color::srgb(FG)))
            .child(text("Choose a SegTest comparison YAML with two or more models. SegTest writes predictions, latency metrics, and a visual comparison report.").color(Color::srgb(MUTED)))
            .child(text(format!("Config: {}",s.selected_config.as_ref().map(|p|p.display().to_string()).unwrap_or_else(||"not selected".into()))).color(Color::srgb(FG)))
            .child(action_button("Choose comparison config","compare-config",BLUE,|_s,tx|{
                tx.open_file(FileDialogOptions{title:"Select SegTest compare YAML".into(),..Default::default()},
                    |s:&mut State,result,_| if let Ok(Some(path))=result {s.selected_config=Some(path);});
            }))
            .child(action_button("Run model comparison","compare-models-run",TEAL,|s,_|s.start_model_comparison())),
    };
    col()
        .w_full()
        .gap(16.0)
        .child(page_title(
            "Compare",
            "Dataset, ground-truth, and model-output comparison",
        ))
        .child(modes)
        .child(
            el().w_full()
                .padding(16.0)
                .radius(10.0)
                .fill(Color::srgb(PANEL))
                .child(body),
        )
        .child(text("RESULT").color(Color::srgb(MUTED)))
        .child(
            el().w_full()
                .padding(16.0)
                .radius(10.0)
                .fill(Color::srgb(PANEL))
                .child(text(s.result.clone()).color(Color::srgb(FG))),
        )
}

fn file_hash(path: &Path) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Some(format!("{:x}", hasher.finalize()))
}

fn compare_datasets(a: &Dataset, b: &Dataset) -> String {
    let left = a
        .samples
        .iter()
        .map(|s| (s.relative_path.as_str(), s))
        .collect::<std::collections::HashMap<_, _>>();
    let right = b
        .samples
        .iter()
        .map(|s| (s.relative_path.as_str(), s))
        .collect::<std::collections::HashMap<_, _>>();
    let added = right.keys().filter(|key| !left.contains_key(**key)).count();
    let removed = left.keys().filter(|key| !right.contains_key(**key)).count();
    let common = left.keys().filter(|key| right.contains_key(**key)).count();
    let mut changed_bytes = 0usize;
    let mut annotation_deltas = 0usize;
    for (relative, sample_a) in &left {
        if let Some(sample_b) = right.get(*relative) {
            if sample_a.bytes != sample_b.bytes
                || file_hash(Path::new(&sample_a.path)) != file_hash(Path::new(&sample_b.path))
            {
                changed_bytes += 1;
            }
            if sample_a.annotations != sample_b.annotations {
                annotation_deltas += 1;
            }
        }
    }
    format!(
        "Dataset comparison\nA: {} ({} images)\nB: {} ({} images)\nMatched relative paths: {common}\nAdded in B: {added}\nRemoved from B: {removed}\nChanged image content: {changed_bytes}\nAnnotation-count differences: {annotation_deltas}\n\nImages are matched by relative path. SHA-256 is calculated for common paths on demand; this can take time on large datasets. Annotation geometry is not yet compared.",
        a.name, a.sample_count, b.name, b.sample_count
    )
}

fn evaluate_predictions(dataset: &str, predictions: &Path) -> String {
    let script = local_code_twin().join("synview/tools/evaluate_predictions.py");
    if !script.exists() {
        return "Evaluation helper is not installed yet.".into();
    }
    let venv = segtest_dir().join(".venv/bin/python");
    let python = if venv.exists() {
        venv
    } else {
        PathBuf::from("python3")
    };
    let _ = fs::create_dir_all(reports_dir());
    let report_path = reports_dir().join(format!("evaluation-{}.json", timestamp()));
    match Command::new(python)
        .arg(script)
        .arg("--dataset")
        .arg(dataset)
        .arg("--predictions")
        .arg(predictions)
        .arg("--output")
        .arg(&report_path)
        .output()
    {
        Ok(out) if out.status.success() => format!(
            "{}\n\nSaved report: {}",
            String::from_utf8_lossy(&out.stdout),
            report_path.display()
        ),
        Ok(out) => format!(
            "Evaluation failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(e) => format!("Could not start evaluator: {e}"),
    }
}

fn reports_page() -> El {
    let mut reports = col().gap(8.0);
    let mut files = Vec::new();
    if let Ok(entries) = WalkDir::new(segtest_dir().join("runs"))
        .max_depth(4)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
    {
        for e in entries {
            if e.file_type().is_file()
                && matches!(
                    e.file_name().to_str(),
                    Some(
                        "comparison_report.html"
                            | "comparison_data.json"
                            | "comparison.csv"
                            | "benchmark.csv"
                            | "evaluation.json"
                    )
                )
            {
                files.push(e.path().to_path_buf());
            }
        }
    }
    if let Ok(entries) = fs::read_dir(reports_dir()) {
        files.extend(
            entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|ext| ext == "json")),
        );
    }
    files.sort_by_key(|p| std::cmp::Reverse(p.metadata().and_then(|m| m.modified()).ok()));
    if files.is_empty() {
        reports = reports.child(
            text("No reports found. Run a SegTest experiment first.").color(Color::srgb(MUTED)),
        );
    }
    for (i, p) in files.iter().take(30).enumerate() {
        reports = reports.child(
            el().key(format!("report-{i}"))
                .w_full()
                .padding(10.0)
                .radius(8.0)
                .fill(Color::srgb(PANEL))
                .child(
                    col()
                        .gap(3.0)
                        .child(
                            text(
                                p.file_name()
                                    .and_then(|x| x.to_str())
                                    .unwrap_or("report")
                                    .to_string(),
                            )
                            .color(Color::srgb(FG)),
                        )
                        .child(text(p.display().to_string()).color(Color::srgb(MUTED))),
                ),
        );
    }
    col()
        .w_full()
        .gap(14.0)
        .child(page_title(
            "Reports",
            "Generated reports and benchmark artifacts",
        ))
        .child(reports)
}

fn view(s: &State, _: &mut Cx<State>) -> El {
    let title = match s.page {
        Page::Overview => "Workspace",
        Page::Datasets => "Dataset explorer",
        Page::Models => "Model registry",
        Page::Experiments => "Experiment manager",
        Page::Compare => "Comparison lab",
        Page::Reports => "Reports",
    };
    let content = match s.page {
        Page::Overview => overview(s),
        Page::Datasets => datasets_page(s),
        Page::Models => models_page(s),
        Page::Experiments => experiments_page(s),
        Page::Compare => compare_page(s),
        Page::Reports => reports_page(),
    };
    let sidebar = col()
        .w(220.0)
        .h_full()
        .padding(16.0)
        .gap(9.0)
        .fill(Color::srgb(SIDEBAR))
        .child(text("SYNVIEW").font(type_::TITLE).color(Color::srgb(FG)))
        .child(text("SEGMENTATION STUDIO").color(Color::srgb(MUTED)))
        .child(el().h(1.0).w_full().fill(Color::srgb(BORDER)))
        .child(nav_button(
            "Overview",
            Page::Overview,
            s.page == Page::Overview,
            "nav-overview",
        ))
        .child(nav_button(
            "Datasets",
            Page::Datasets,
            s.page == Page::Datasets,
            "nav-datasets",
        ))
        .child(nav_button(
            "Models",
            Page::Models,
            s.page == Page::Models,
            "nav-models",
        ))
        .child(nav_button(
            "Experiments",
            Page::Experiments,
            s.page == Page::Experiments,
            "nav-experiments",
        ))
        .child(nav_button(
            "Compare",
            Page::Compare,
            s.page == Page::Compare,
            "nav-compare",
        ))
        .child(nav_button(
            "Reports",
            Page::Reports,
            s.page == Page::Reports,
            "nav-reports",
        ))
        .child(el().grow(1.0))
        .child(text("RUNE · NATIVE GPU UI").color(Color::srgb(MUTED)))
        .child(text(format!("{} datasets", s.datasets.len())).color(Color::srgb(TEAL)));
    let header = row()
        .w_full()
        .h(58.0)
        .padding(14.0)
        .fill(Color::srgb(BG))
        .child(
            col()
                .grow(1.0)
                .child(text(title).color(Color::srgb(FG)))
                .child(text(s.status.clone()).color(Color::srgb(MUTED))),
        )
        .child(text("e-con · CSB2304").color(Color::srgb(MUTED)));
    row()
        .w_full()
        .h_full()
        .fill(Color::srgb(BG))
        .child(sidebar)
        .child(
            col()
                .grow(1.0)
                .h_full()
                .fill(Color::srgb(BG))
                .child(header)
                .child(
                    col()
                        .grow(1.0)
                        .padding(20.0)
                        .gap(14.0)
                        .scroll(ScrollSpec::default())
                        .child(content),
                ),
        )
}

fn setup_state(state: &mut State, waker: Waker) {
    state.waker = Some(waker);
}

fn poll_background(state: &mut State, _now: f64, _tx: &mut Tx) -> bool {
    let old_status = state.status.clone();
    let old_index = state.index_progress.clone();
    let old_run = state.run_progress.clone();
    let old_datasets = state.datasets.len();
    state.poll_index();
    state.refresh_run();
    old_status != state.status
        || old_index != state.index_progress
        || old_run != state.run_progress
        || old_datasets != state.datasets.len()
}

fn main() {
    rune::run(AppSpec::<State> {
        setup: Some(setup_state),
        poll: Some(poll_background),
        ..AppSpec::new(
            "SynView — SegTest Studio",
            (1560.0, 980.0),
            State::default,
            view,
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};
    #[test]
    fn capture_review_screenshots() {
        if !rune::render::Gpu::test_adapter_available() {
            eprintln!("Skipping native screenshot capture: no headless GPU adapter");
            return;
        }
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("screenshots");
        fs::create_dir_all(&dir).unwrap();
        let state = State::default();
        let (page_name, filename) = match state.page {
            Page::Overview => ("overview", "01-overview.png"),
            Page::Datasets => ("datasets", "02-datasets.png"),
            Page::Models => ("models", "03-models.png"),
            Page::Experiments => ("experiments", "04-experiments.png"),
            Page::Compare => ("compare", "05-compare.png"),
            Page::Reports => ("reports", "06-reports.png"),
        };
        eprintln!("Capturing SynView {page_name} screen");
        let app = rune::App::new(AppSpec::new(
            "SynView review",
            (1560.0, 980.0),
            State::default,
            view,
        ));
        rune::tooling::headless::headless(
            app,
            rune::tooling::Args {
                snap: Some(dir.join(filename)),
                at: Some(0.1),
                fps: 30.0,
                scale: Some(1.0),
                ..Default::default()
            },
        );
    }

    #[test]
    fn coco_compressed_rle_decodes_column_major_runs() {
        assert_eq!(decode_coco_rle("52203"), vec![5, 2, 2, 2, 5]);
    }

    #[test]
    fn dataset_scan_observes_cancellation_flag() {
        let root = std::env::temp_dir().join(format!("synview-cancel-{}", timestamp()));
        fs::create_dir_all(&root).unwrap();
        image::RgbaImage::new(4, 4)
            .save(root.join("sample.png"))
            .unwrap();
        let cancel = AtomicBool::new(true);
        let result = scan_dataset_cancellable(&root, Some(&cancel), None);
        assert!(matches!(result, Err(error) if error.contains("cancelled")));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn initial_workspace_renders_headlessly() {
        let mut rt = Runtime::new(State::default(), view, (1560.0, 980.0), Env::default());
        rt.frame(0.0);
        assert!(rt.find("nav-datasets").is_some());
        assert!(rt.find("nav-compare").is_some());
    }
    #[test]
    fn dataset_scanner_rejects_empty_directory() {
        let p = std::env::temp_dir().join("synview-empty-test");
        let _ = fs::create_dir_all(&p);
        assert!(scan_dataset(&p).is_err());
        let _ = fs::remove_dir_all(p);
    }

    #[test]
    fn dataset_scanner_indexes_yolo_samples_and_annotation_counts() {
        let root = std::env::temp_dir().join(format!("synview-scan-test-{}", timestamp()));
        fs::create_dir_all(root.join("images")).unwrap();
        fs::create_dir_all(root.join("labels")).unwrap();
        image::RgbImage::new(24, 18)
            .save(root.join("images/sample.png"))
            .unwrap();
        fs::write(
            root.join("labels/sample.txt"),
            "0 0.5 0.5 0.4 0.4\n1 0.2 0.2 0.1 0.1\n",
        )
        .unwrap();
        let dataset = scan_dataset(&root).unwrap();
        assert_eq!(dataset.sample_count, 1);
        assert_eq!(dataset.annotated_count, 1);
        assert_eq!(dataset.annotation_count, 2);
        assert_eq!(dataset.samples[0].width, 24);
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn dataset_scanner_reads_coco_instance_counts() {
        let root = std::env::temp_dir().join(format!("synview-coco-test-{}", timestamp()));
        fs::create_dir_all(root.join("images")).unwrap();
        fs::create_dir_all(root.join("annotations")).unwrap();
        image::RgbImage::new(32, 20)
            .save(root.join("images/sample.png"))
            .unwrap();
        fs::write(
            root.join("annotations/instances.json"),
            r#"{"images":[{"id":1,"file_name":"images/sample.png"}],"categories":[{"id":4,"name":"box"}],"annotations":[{"id":1,"image_id":1,"category_id":4,"bbox":[2,3,10,8]}]}"#,
        )
        .unwrap();
        let dataset = scan_dataset(&root).unwrap();
        assert_eq!(dataset.annotation_count, 1);
        assert_eq!(dataset.class_count, 1);
        assert_eq!(dataset.samples[0].annotations, 1);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn dataset_browser_renders_an_imported_sample() {
        let root = std::env::temp_dir().join(format!("synview-browser-test-{}", timestamp()));
        fs::create_dir_all(root.join("images")).unwrap();
        image::RgbImage::new(16, 16)
            .save(root.join("images/sample.png"))
            .unwrap();
        let dataset = scan_dataset(&root).unwrap();
        let mut state = State::default();
        state.datasets = vec![dataset];
        state.selected_dataset = 0;
        state.selected_sample = 0;
        state.page = Page::Datasets;
        state.preview_selected();
        let mut runtime = Runtime::new(state, view, (1560.0, 980.0), Env::default());
        runtime.frame(0.0);
        assert!(runtime.find("dataset-0").is_some());
        assert!(runtime.find("sample-0").is_some());
        let _ = fs::remove_dir_all(root);
    }
}
