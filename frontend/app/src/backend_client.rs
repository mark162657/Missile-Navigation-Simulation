use crate::models::{
    DemMeta, EngineStatus, MissileProfile, MissionResult, PlanRequest, PlanResponse, TelemetryFrame,
};
use crossbeam_channel::{Receiver, Sender, unbounded};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub enum BackendEvent {
    Ready(u16),
    StartupError(String),
    CatalogLoaded {
        dems: Vec<DemMeta>,
        profiles: Vec<MissileProfile>,
        engines: Option<EngineStatus>,
    },
    CacheEnsured(Result<DemMeta, String>),
    PlanFinished {
        seq: u64,
        result: Result<PlanResponse, String>,
    },
    ProfileSaved(Result<Vec<MissileProfile>, String>),
    LiveLog(String),
    LiveFrame(TelemetryFrame),
    LiveState {
        paused: Option<bool>,
        speed: Option<f64>,
    },
    LiveResult {
        result: MissionResult,
        flightlog: Option<String>,
        trajectory: Option<Vec<[f64; 3]>>,
    },
    LiveError(String),
    LiveClosed,
}

#[derive(Debug)]
pub enum LiveCommand {
    Pause,
    Resume,
    Speed(f64),
    Stop,
}

pub struct BackendClient {
    project_root: PathBuf,
    port: u16,
    base_url: String,
    child: Option<Child>,
    ev_tx: Sender<BackendEvent>,
    pub ev_rx: Receiver<BackendEvent>,
    live_cmd_tx: Option<Sender<LiveCommand>>,
    live_stop_flag: Option<Arc<AtomicBool>>,
    pub connected: bool,
    pub status_text: String,
}

impl BackendClient {
    pub fn start(project_root: PathBuf) -> Self {
        let (ev_tx, ev_rx) = unbounded();
        let port = pick_free_port().unwrap_or(8765);
        let base_url = format!("http://127.0.0.1:{port}");
        let child = spawn_python_backend(&project_root, port);

        let tx_boot = ev_tx.clone();
        let url_boot = base_url.clone();
        let spawned_ok = child.is_some();
        let _ = std::thread::Builder::new()
            .name("backend-boot".into())
            .spawn(move || {
                if !spawned_ok {
                    let _ = tx_boot.send(BackendEvent::StartupError(
                        "Failed to locate Python interpreter to launch simulation bridge.".into(),
                    ));
                    return;
                }
                let agent = ureq::AgentBuilder::new()
                    .timeout_connect(Duration::from_millis(600))
                    .timeout_read(Duration::from_secs(2))
                    .build();
                let deadline = Instant::now() + Duration::from_secs(25);
                let health = format!("{url_boot}/healthz");
                while Instant::now() < deadline {
                    if let Ok(resp) = agent.get(&health).call() {
                        if resp.status() == 200 {
                            let _ = tx_boot.send(BackendEvent::Ready(port));
                            fetch_catalog(&agent, &url_boot, &tx_boot);
                            return;
                        }
                    }
                    std::thread::sleep(Duration::from_millis(160));
                }
                let _ = tx_boot.send(BackendEvent::StartupError(
                    "Simulation bridge did not respond on /healthz within 25s.".into(),
                ));
            });

        Self {
            project_root,
            port,
            base_url,
            child,
            ev_tx,
            ev_rx,
            live_cmd_tx: None,
            live_stop_flag: None,
            connected: false,
            status_text: "Starting simulation bridge…".to_string(),
        }
    }

    pub fn refresh_catalog(&self) {
        let tx = self.ev_tx.clone();
        let url = self.base_url.clone();
        let _ = std::thread::spawn(move || {
            let agent = ureq::AgentBuilder::new()
                .timeout_read(Duration::from_secs(20))
                .build();
            fetch_catalog(&agent, &url, &tx);
        });
    }

    pub fn ensure_dem_cache(&self, dem_name: String) {
        let tx = self.ev_tx.clone();
        let url = format!("{}/api/dems/{}/ensure_cache", self.base_url, url_encode(&dem_name));
        let _ = std::thread::spawn(move || {
            let agent = ureq::AgentBuilder::new()
                .timeout_read(Duration::from_secs(300))
                .build();
            let res = agent
                .post(&url)
                .call()
                .map_err(err_msg)
                .and_then(|r| r.into_json::<DemMeta>().map_err(|e| e.to_string()));
            let _ = tx.send(BackendEvent::CacheEnsured(res));
        });
    }

    pub fn run_plan(&self, seq: u64, req: PlanRequest) {
        let tx = self.ev_tx.clone();
        let url = format!("{}/api/plan", self.base_url);
        let _ = std::thread::spawn(move || {
            let agent = ureq::AgentBuilder::new()
                .timeout_read(Duration::from_secs(600))
                .build();
            let result = agent
                .post(&url)
                .send_json(serde_json::to_value(&req).unwrap_or_default())
                .map_err(err_msg)
                .and_then(|r| r.into_json::<PlanResponse>().map_err(|e| e.to_string()));
            let _ = tx.send(BackendEvent::PlanFinished { seq, result });
        });
    }

    pub fn save_profile(&self, profile: MissileProfile) {
        let tx = self.ev_tx.clone();
        let url = format!("{}/api/profiles", self.base_url);
        let _ = std::thread::spawn(move || {
            let agent = ureq::AgentBuilder::new()
                .timeout_read(Duration::from_secs(15))
                .build();
            let result = agent
                .post(&url)
                .send_json(serde_json::to_value(&profile).unwrap_or_default())
                .map_err(err_msg)
                .and_then(|r| r.into_json::<Vec<MissileProfile>>().map_err(|e| e.to_string()));
            let _ = tx.send(BackendEvent::ProfileSaved(result));
        });
    }

    pub fn start_live(&mut self, launch_spec: serde_json::Value) {
        self.stop_live();
        let (cmd_tx, cmd_rx) = unbounded::<LiveCommand>();
        let stop_flag = Arc::new(AtomicBool::new(false));
        self.live_cmd_tx = Some(cmd_tx);
        self.live_stop_flag = Some(stop_flag.clone());

        let tx = self.ev_tx.clone();
        let ws_url = format!("ws://127.0.0.1:{}/ws/live", self.port);
        let _ = std::thread::Builder::new()
            .name("live-ws".into())
            .spawn(move || {
                run_live_ws(ws_url, launch_spec, cmd_rx, stop_flag, tx);
            });
    }

    pub fn send_live_cmd(&self, cmd: LiveCommand) {
        if let Some(tx) = &self.live_cmd_tx {
            let _ = tx.send(cmd);
        }
    }

    pub fn stop_live(&mut self) {
        if let Some(flag) = &self.live_stop_flag {
            flag.store(true, Ordering::SeqCst);
        }
        if let Some(tx) = self.live_cmd_tx.take() {
            let _ = tx.send(LiveCommand::Stop);
        }
        self.live_stop_flag = None;
    }

    #[allow(dead_code)]
    pub fn project_root(&self) -> &Path {
        &self.project_root
    }
}

impl Drop for BackendClient {
    fn drop(&mut self) {
        self.stop_live();
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn fetch_catalog(agent: &ureq::Agent, base_url: &str, tx: &Sender<BackendEvent>) {
    let dems: Vec<DemMeta> = agent
        .get(&format!("{base_url}/api/dems"))
        .call()
        .ok()
        .and_then(|r| r.into_json().ok())
        .unwrap_or_default();
    let profiles: Vec<MissileProfile> = agent
        .get(&format!("{base_url}/api/profiles"))
        .call()
        .ok()
        .and_then(|r| r.into_json().ok())
        .unwrap_or_default();
    let engines: Option<EngineStatus> = agent
        .get(&format!("{base_url}/api/engines"))
        .call()
        .ok()
        .and_then(|r| r.into_json().ok());
    let _ = tx.send(BackendEvent::CatalogLoaded {
        dems: dems.into_iter().filter(|d| d.error.is_none()).collect(),
        profiles,
        engines,
    });
}

fn run_live_ws(
    ws_url: String,
    launch_spec: serde_json::Value,
    cmd_rx: Receiver<LiveCommand>,
    stop_flag: Arc<AtomicBool>,
    ev_tx: Sender<BackendEvent>,
) {
    use tungstenite::Message;

    let (mut socket, _) = match tungstenite::connect(&ws_url) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = ev_tx.send(BackendEvent::LiveError(format!("WebSocket connect failed: {e}")));
            let _ = ev_tx.send(BackendEvent::LiveClosed);
            return;
        }
    };

    // Set short read timeout so we can promptly flush outgoing pause/speed/stop commands
    if let tungstenite::stream::MaybeTlsStream::Plain(tcp) = socket.get_mut() {
        let _ = tcp.set_read_timeout(Some(Duration::from_millis(25)));
    }

    if let Err(e) = socket.send(Message::Text(launch_spec.to_string().into())) {
        let _ = ev_tx.send(BackendEvent::LiveError(format!("Launch send failed: {e}")));
        let _ = ev_tx.send(BackendEvent::LiveClosed);
        return;
    }

    loop {
        while let Ok(cmd) = cmd_rx.try_recv() {
            let payload = match cmd {
                LiveCommand::Pause => r#"{"cmd":"pause"}"#.to_string(),
                LiveCommand::Resume => r#"{"cmd":"resume"}"#.to_string(),
                LiveCommand::Speed(f) => format!(r#"{{"cmd":"speed","factor":{f}}}"#),
                LiveCommand::Stop => {
                    let _ = socket.send(Message::Text(r#"{"cmd":"stop"}"#.into()));
                    let _ = socket.close(None);
                    let _ = ev_tx.send(BackendEvent::LiveClosed);
                    return;
                }
            };
            let _ = socket.send(Message::Text(payload.into()));
        }
        if stop_flag.load(Ordering::SeqCst) {
            let _ = socket.send(Message::Text(r#"{"cmd":"stop"}"#.into()));
            let _ = socket.close(None);
            break;
        }

        match socket.read() {
            Ok(Message::Text(txt)) => {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    match v.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                        "frame" => {
                            if let Some(fval) = v.get("frame") {
                                if let Ok(frame) =
                                    serde_json::from_value::<TelemetryFrame>(fval.clone())
                                {
                                    let _ = ev_tx.send(BackendEvent::LiveFrame(frame));
                                }
                            }
                        }
                        "log" => {
                            if let Some(line) = v.get("line").and_then(|s| s.as_str()) {
                                let _ = ev_tx.send(BackendEvent::LiveLog(line.to_string()));
                            }
                        }
                        "state" => {
                            let paused = v.get("paused").and_then(|b| b.as_bool());
                            let speed = v.get("speed").and_then(|n| n.as_f64());
                            let _ = ev_tx.send(BackendEvent::LiveState { paused, speed });
                        }
                        "result" => {
                            if let Some(rval) = v.get("result") {
                                if let Ok(result) =
                                    serde_json::from_value::<MissionResult>(rval.clone())
                                {
                                    let flightlog = v
                                        .get("flightlog")
                                        .and_then(|s| s.as_str())
                                        .map(|s| s.to_string());
                                    let trajectory = v
                                        .get("trajectory")
                                        .and_then(|t| serde_json::from_value(t.clone()).ok());
                                    let _ = ev_tx.send(BackendEvent::LiveResult {
                                        result,
                                        flightlog,
                                        trajectory,
                                    });
                                }
                            }
                        }
                        "error" => {
                            let msg = v
                                .get("message")
                                .and_then(|s| s.as_str())
                                .unwrap_or("Simulation error")
                                .to_string();
                            let _ = ev_tx.send(BackendEvent::LiveError(msg));
                        }
                        _ => {}
                    }
                }
            }
            Ok(Message::Close(_)) => break,
            Ok(_) => {}
            Err(tungstenite::Error::Io(ref io_err))
                if io_err.kind() == std::io::ErrorKind::WouldBlock
                    || io_err.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => break,
        }
    }

    let _ = ev_tx.send(BackendEvent::LiveClosed);
}

fn spawn_python_backend(project_root: &Path, port: u16) -> Option<Child> {
    let run_script = project_root.join("frontend").join("run.py");
    if !run_script.exists() {
        return None;
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = std::env::var("MISSILE_PYTHON") {
        candidates.push(PathBuf::from(explicit));
    }
    if cfg!(target_os = "windows") {
        candidates.push(project_root.join(".venv").join("Scripts").join("python.exe"));
        candidates.push(PathBuf::from("python"));
        candidates.push(PathBuf::from("py"));
    } else {
        candidates.push(project_root.join(".venv").join("bin").join("python"));
        candidates.push(project_root.join(".venv").join("bin").join("python3"));
        candidates.push(PathBuf::from("python3"));
        candidates.push(PathBuf::from("python"));
    }

    for exe in candidates {
        let mut cmd = Command::new(&exe);
        cmd.arg(&run_script)
            .arg("--backend-only")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .current_dir(project_root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Ok(child) = cmd.spawn() {
            return Some(child);
        }
    }
    None
}

fn pick_free_port() -> Option<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").ok()?;
    Some(listener.local_addr().ok()?.port())
}

fn err_msg(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(code, resp) => {
            if let Ok(v) = resp.into_json::<serde_json::Value>() {
                if let Some(d) = v.get("detail").and_then(|s| s.as_str()) {
                    return d.to_string();
                }
            }
            format!("HTTP {code}")
        }
        other => other.to_string(),
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Locate the project root containing `data/` and `frontend/`.
pub fn find_project_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("MISSILE_PROJECT_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("data").exists() {
            return p;
        }
    }
    let mut dirs = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.to_path_buf());
        }
    }
    for start in dirs {
        let mut cur = start.as_path();
        loop {
            if cur.join("data").join("dem").exists() && cur.join("frontend").join("backend").exists() {
                return cur.to_path_buf();
            }
            match cur.parent() {
                Some(parent) => cur = parent,
                None => break,
            }
        }
    }
    PathBuf::from(".")
}
