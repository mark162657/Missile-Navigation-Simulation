use crate::models::GeoBounds;
use crossbeam_channel::{Receiver, Sender, unbounded};
use image::GenericImageView;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BasemapProvider {
    Satellite,
    Topo,
    Terrain,
    Dark,
    None,
}

impl BasemapProvider {
    pub fn label(self) -> &'static str {
        match self {
            Self::Satellite => "Satellite",
            Self::Topo => "Topographic",
            Self::Terrain => "OpenTopo",
            Self::Dark => "Dark",
            Self::None => "DEM Only (Offline)",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Satellite => "esri_sat",
            Self::Topo => "esri_topo",
            Self::Terrain => "opentopo",
            Self::Dark => "carto_dark",
            Self::None => "none",
        }
    }

    pub fn max_zoom(self) -> u8 {
        match self {
            Self::Satellite => 17,
            Self::Topo => 17,
            Self::Terrain => 16,
            Self::Dark => 17,
            Self::None => 0,
        }
    }

    pub fn tile_url(self, z: u8, x: u32, y: u32) -> Option<String> {
        match self {
            Self::Satellite => Some(format!(
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            )),
            Self::Topo => Some(format!(
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}"
            )),
            Self::Terrain => {
                let sub = ["a", "b", "c"][((x + y) % 3) as usize];
                Some(format!("https://{sub}.tile.opentopomap.org/{z}/{x}/{y}.png"))
            }
            Self::Dark => {
                let sub = ["a", "b", "c", "d"][((x + y) % 4) as usize];
                Some(format!(
                    "https://{sub}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}.png"
                ))
            }
            Self::None => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileKey {
    pub provider: BasemapProvider,
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DecodedTile {
    pub key: TileKey,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Stitched high-res satellite mosaic for draping onto the 3D terrain mesh with exact Web Mercator UVs.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SatelliteMosaic {
    pub id: u64,
    pub provider: BasemapProvider,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Exact Web Mercator [0..1] X and Y ranges covered by this mosaic texture.
    pub merc_x0: f64,
    pub merc_x1: f64,
    pub merc_y0: f64,
    pub merc_y1: f64,
}

#[derive(Debug)]
enum WorkerJob {
    Single(TileKey),
    Mosaic {
        id: u64,
        provider: BasemapProvider,
        bounds: GeoBounds,
        max_tiles_axis: u32,
    },
}

#[derive(Debug)]
enum WorkerResult {
    Single(TileKey, Option<DecodedTile>),
    Mosaic(SatelliteMosaic),
}

pub struct TileCache {
    disk_dir: PathBuf,
    job_tx: Sender<WorkerJob>,
    res_rx: Receiver<WorkerResult>,
    tiles: HashMap<TileKey, Option<Arc<DecodedTile>>>,
    lru: VecDeque<TileKey>,
    inflight: HashSet<TileKey>,
    max_ram_tiles: usize,
    latest_mosaics: HashMap<u64, SatelliteMosaic>,
}

impl TileCache {
    pub fn new(project_root: &Path) -> Self {
        let disk_dir = project_root.join("data").join("dem").join("cache").join("tiles");
        let _ = fs::create_dir_all(&disk_dir);

        let (job_tx, job_rx) = unbounded::<WorkerJob>();
        let (res_tx, res_rx) = unbounded::<WorkerResult>();

        // 6 lightweight synchronous HTTP workers using ureq (rustls, zero Tokio bloat)
        let worker_count = 6usize;
        for idx in 0..worker_count {
            let rx = job_rx.clone();
            let tx = res_tx.clone();
            let dir = disk_dir.clone();
            let _ = std::thread::Builder::new()
                .name(format!("tile-worker-{idx}"))
                .spawn(move || {
                    let agent = ureq::AgentBuilder::new()
                        .timeout_connect(Duration::from_secs(6))
                        .timeout_read(Duration::from_secs(12))
                        .user_agent("MissileGNCStudio/0.2")
                        .build();
                    while let Ok(job) = rx.recv() {
                        match job {
                            WorkerJob::Single(key) => {
                                let tile = fetch_or_load_tile(&agent, &dir, key);
                                let _ = tx.send(WorkerResult::Single(key, tile));
                            }
                            WorkerJob::Mosaic {
                                id,
                                provider,
                                bounds,
                                max_tiles_axis,
                            } => {
                                if let Some(mosaic) =
                                    build_mosaic(&agent, &dir, id, provider, &bounds, max_tiles_axis)
                                {
                                    let _ = tx.send(WorkerResult::Mosaic(mosaic));
                                }
                            }
                        }
                    }
                });
        }

        Self {
            disk_dir,
            job_tx,
            res_rx,
            tiles: HashMap::new(),
            lru: VecDeque::new(),
            inflight: HashSet::new(),
            max_ram_tiles: 384,
            latest_mosaics: HashMap::new(),
        }
    }

    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Ok(msg) = self.res_rx.try_recv() {
            changed = true;
            match msg {
                WorkerResult::Single(key, tile) => {
                    self.inflight.remove(&key);
                    self.insert_tile(key, tile.map(Arc::new));
                }
                WorkerResult::Mosaic(m) => {
                    self.latest_mosaics.insert(m.id, m);
                }
            }
        }
        changed
    }

    fn insert_tile(&mut self, key: TileKey, val: Option<Arc<DecodedTile>>) {
        if self.tiles.insert(key, val).is_none() {
            self.lru.push_back(key);
            while self.lru.len() > self.max_ram_tiles {
                if let Some(old) = self.lru.pop_front() {
                    self.tiles.remove(&old);
                }
            }
        }
    }

    /// Look up a decoded tile from RAM, or enqueue async disk/HTTP fetch.
    pub fn get_or_request(&mut self, key: TileKey) -> Option<Arc<DecodedTile>> {
        if key.provider == BasemapProvider::None {
            return None;
        }
        if let Some(entry) = self.tiles.get(&key) {
            return entry.clone();
        }
        if self.inflight.insert(key) {
            let _ = self.job_tx.send(WorkerJob::Single(key));
        }
        None
    }

    /// Request a stitched satellite/topo mosaic for a 3D terrain mesh bounding box.
    pub fn request_mosaic(
        &mut self,
        id: u64,
        provider: BasemapProvider,
        bounds: GeoBounds,
        max_tiles_axis: u32,
    ) {
        if provider == BasemapProvider::None {
            return;
        }
        let _ = self.job_tx.send(WorkerJob::Mosaic {
            id,
            provider,
            bounds,
            max_tiles_axis,
        });
    }

    pub fn take_mosaic(&mut self, id: u64) -> Option<SatelliteMosaic> {
        self.latest_mosaics.remove(&id)
    }

    #[allow(dead_code)]
    pub fn disk_dir(&self) -> &Path {
        &self.disk_dir
    }
}

// --- Web Mercator helpers (EPSG:3857 normalized [0, 1]) ---------------------

pub fn lon_to_merc_x(lon: f64) -> f64 {
    ((lon + 180.0) / 360.0).clamp(0.0, 1.0)
}

pub fn lat_to_merc_y(lat: f64) -> f64 {
    let clamped = lat.clamp(-85.05112878, 85.05112878);
    let rad = clamped.to_radians();
    (0.5 - (rad.tan() + 1.0 / rad.cos()).ln() / (2.0 * std::f64::consts::PI)).clamp(0.0, 1.0)
}

pub fn merc_x_to_lon(mx: f64) -> f64 {
    mx * 360.0 - 180.0
}

pub fn merc_y_to_lat(my: f64) -> f64 {
    let n = std::f64::consts::PI * (1.0 - 2.0 * my);
    n.sinh().atan().to_degrees()
}

fn tile_disk_path(dir: &Path, key: TileKey) -> PathBuf {
    dir.join(key.provider.slug())
        .join(key.z.to_string())
        .join(key.x.to_string())
        .join(format!("{}.img", key.y))
}

fn fetch_or_load_tile(agent: &ureq::Agent, dir: &Path, key: TileKey) -> Option<DecodedTile> {
    let path = tile_disk_path(dir, key);
    if let Ok(bytes) = fs::read(&path) {
        if let Some(tile) = decode_tile(key, &bytes) {
            return Some(tile);
        }
    }
    let url = key.provider.tile_url(key.z, key.x, key.y)?;
    let resp = agent.get(&url).call().ok()?;
    let mut bytes = Vec::with_capacity(32 * 1024);
    use std::io::Read;
    resp.into_reader().take(4 * 1024 * 1024).read_to_end(&mut bytes).ok()?;
    let tile = decode_tile(key, &bytes)?;
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&path, &bytes);
    Some(tile)
}

fn decode_tile(key: TileKey, bytes: &[u8]) -> Option<DecodedTile> {
    let img = image::load_from_memory(bytes).ok()?;
    let (w, h) = img.dimensions();
    let rgba = img.to_rgba8().into_raw();
    Some(DecodedTile {
        key,
        width: w,
        height: h,
        rgba,
    })
}

/// Stitch a crisp RGBA8 satellite mosaic covering `bounds` up to `max_tiles_axis x max_tiles_axis`.
/// Fetches tiles in parallel with rayon so a 5x5 grid finishes in ~0.4-1.2s (or <15ms cached).
fn build_mosaic(
    agent: &ureq::Agent,
    dir: &Path,
    id: u64,
    provider: BasemapProvider,
    bounds: &GeoBounds,
    max_tiles_axis: u32,
) -> Option<SatelliteMosaic> {
    use rayon::prelude::*;

    let mx0 = lon_to_merc_x(bounds.west);
    let mx1 = lon_to_merc_x(bounds.east);
    let my0 = lat_to_merc_y(bounds.north); // north = smaller mercator Y
    let my1 = lat_to_merc_y(bounds.south);

    let max_z = provider.max_zoom().min(15);
    let mut chosen_z = 2u8;
    for z in 2..=max_z {
        let n = (1u32 << z) as f64;
        let tx0 = (mx0 * n).floor() as u32;
        let tx1 = ((mx1 * n).floor() as u32).min((1u32 << z) - 1);
        let ty0 = (my0 * n).floor() as u32;
        let ty1 = ((my1 * n).floor() as u32).min((1u32 << z) - 1);
        let nx = tx1.saturating_sub(tx0) + 1;
        let ny = ty1.saturating_sub(ty0) + 1;
        if nx <= max_tiles_axis && ny <= max_tiles_axis {
            chosen_z = z;
        } else {
            break;
        }
    }

    let n = 1u32 << chosen_z;
    let nf = n as f64;
    let tx0 = (mx0 * nf).floor().clamp(0.0, (n - 1) as f64) as u32;
    let tx1 = (mx1 * nf).floor().clamp(0.0, (n - 1) as f64) as u32;
    let ty0 = (my0 * nf).floor().clamp(0.0, (n - 1) as f64) as u32;
    let ty1 = (my1 * nf).floor().clamp(0.0, (n - 1) as f64) as u32;
    let nx = tx1 - tx0 + 1;
    let ny = ty1 - ty0 + 1;

    let keys: Vec<(u32, u32, TileKey)> = (ty0..=ty1)
        .flat_map(|y| {
            (tx0..=tx1).map(move |x| {
                (
                    x - tx0,
                    y - ty0,
                    TileKey {
                        provider,
                        z: chosen_z,
                        x,
                        y,
                    },
                )
            })
        })
        .collect();

    let fetched: Vec<(u32, u32, Option<DecodedTile>)> = keys
        .into_par_iter()
        .map(|(gx, gy, key)| (gx, gy, fetch_or_load_tile(agent, dir, key)))
        .collect();

    let any_ok = fetched.iter().any(|(_, _, t)| t.is_some());
    if !any_ok {
        return None;
    }

    let tile_sz = 256u32;
    let out_w = nx * tile_sz;
    let out_h = ny * tile_sz;
    let mut rgba = vec![0u8; (out_w * out_h * 4) as usize];
    for (gx, gy, opt) in fetched {
        if let Some(tile) = opt {
            let copy_w = tile.width.min(tile_sz);
            let copy_h = tile.height.min(tile_sz);
            for row in 0..copy_h {
                let src_off = (row * tile.width * 4) as usize;
                let dst_y = gy * tile_sz + row;
                let dst_x = gx * tile_sz;
                let dst_off = ((dst_y * out_w + dst_x) * 4) as usize;
                let len = (copy_w * 4) as usize;
                rgba[dst_off..dst_off + len].copy_from_slice(&tile.rgba[src_off..src_off + len]);
            }
        }
    }

    Some(SatelliteMosaic {
        id,
        provider,
        width: out_w,
        height: out_h,
        rgba,
        merc_x0: tx0 as f64 / nf,
        merc_x1: (tx1 + 1) as f64 / nf,
        merc_y0: ty0 as f64 / nf,
        merc_y1: (ty1 + 1) as f64 / nf,
    })
}
