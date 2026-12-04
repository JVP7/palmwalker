"""Palmwalker: an RL-trained creature walks on your palm; the haptic glove buzzes under each step.
Run: python palmwalker.py [camera] [zoom]   Keys: c calibrate, r reset, q quit
"""
import sys
import os, glob, time, threading, urllib.request
import numpy as np, cv2, mujoco, mediapipe as mp
from palm_env import PalmEnv, quat_from_euler, HALF

_CAM = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ZOOM = float(sys.argv[2]) if len(sys.argv) > 2 else (2.0 if _CAM != 0 else 1.0)
ZOOM_SHIFT = (0.0, -0.5) if _CAM != 0 else (0.0, 0.0)
MAX_TILT = np.radians(9)
DEADZONE = np.radians(4)
TILT_GAIN = 1.0
FLIP_ROLL, FLIP_PITCH = 1, 1
TARGET_EVERY = 3.5
STEP_EFFECT = 1
N_PARTICLES = 700
CREATURE_SCALE = 1.8
MOVE_GAIN = 1.5
SIM_SPEED = 1.6
COLOR = (255, 70, 170)
ZONE_TO_CHANNEL = [[7, 0],   # rows wrist -> fingers, [pinky side, thumb side] = mux channel
                   [6, 1],
                   [5, 2],
                   [4, 3]]

MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                               "hand_landmarker/float16/latest/hand_landmarker.task", MODEL)

class Policy:
    def __init__(self, path):
        p = np.load(path); self.p = {k: p[k] for k in p.files}
    def __call__(self, obs):
        p = self.p
        x = np.clip((obs - p["mean"]) / np.sqrt(p["var"] + p["eps"]), -p["clip"], p["clip"])
        h = np.tanh(p["w0"] @ x + p["b0"]); h = np.tanh(p["w1"] @ h + p["b1"])
        return np.clip(p["w2"] @ h + p["b2"], -1, 1)

class LiveEnv(PalmEnv):
    def __init__(self):
        super().__init__(ep_len=10**9); self.tilt = np.zeros(2)
    def palm_pose(self, t):
        return np.zeros(3), quat_from_euler(self.tilt[0], self.tilt[1])
    def reset(self, seed=None, options=None):
        super().reset(seed); self.d.qpos[0:2] = 0; mujoco.mj_forward(self.m, self.d)
        return self.obs(), {}
    def new_target(self):
        loc = self.torso_local()[:2] if hasattr(self, "d") else np.zeros(2)
        ang = np.arctan2(-loc[1], -loc[0]) + self.rng.uniform(-1.2, 1.2) if np.linalg.norm(loc) > 0.1 \
            else self.rng.uniform(0, 2 * np.pi)
        r = self.rng.uniform(0.3, 0.5)
        self.target = np.array([r * np.cos(ang), r * np.sin(ang)])

class Glove:
    def __init__(self):
        ports = glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/cu.SLAB*")
        self.ser = None; self.last = {}
        if ports:
            import serial
            try:
                self.ser = serial.Serial(ports[0], 115200, timeout=0, write_timeout=0); time.sleep(2)
                print("Glove connected on", ports[0])
            except Exception as e: print("Glove not opened:", e)
        else: print("No glove found, visuals only.")
    def step(self, ch):
        now = time.time()
        if now - self.last.get(ch, 0) < 0.08: return
        self.last[ch] = now
        if self.ser:
            try: self.ser.write(f"{ch},{STEP_EFFECT}\n".encode())
            except Exception: pass

def pointing_score(p):
    L = np.linalg.norm(p[9] - p[0]) + 1e-6
    idx = np.linalg.norm(p[8] - p[0]) / L
    rest = np.mean([np.linalg.norm(p[i] - p[0]) for i in (12, 16, 20)]) / L
    return (idx - 1.2) + (1.65 - rest) if idx > 1.2 and rest < 1.65 else -1.0

def zone_of(x, y):
    return int(np.clip((x + HALF) / (2 * HALF) * 4, 0, 3)), (0 if y < 0 else 1)

class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None; self.fid = 0; self.landmarks = None; self.world = None; self.lm_time = 0
        self.tilt = np.zeros(2); self.paused = False; self.reset = False
        self.snap = None; self.steps = []; self.running = True; self.point = None

def camera_thread(S, cap):
    while S.running:
        ok, f = cap.read()
        if ok:
            if ZOOM > 1:
                h, w = f.shape[:2]; ch, cw = int(h / ZOOM), int(w / ZOOM)
                y0 = int((h - ch) / 2 + ZOOM_SHIFT[1] * h / 2); x0 = int((w - cw) / 2 + ZOOM_SHIFT[0] * w / 2)
                y0 = min(max(y0, 0), h - ch); x0 = min(max(x0, 0), w - cw)
                f = f[y0:y0+ch, x0:x0+cw]
            if f.shape[1] > 960: f = cv2.resize(f, (960, int(f.shape[0] * 960 / f.shape[1])))
            with S.lock: S.frame = cv2.flip(f, 1); S.fid += 1
        else: time.sleep(0.01)

def sim_thread(S, env, pol, glove):
    obs, _ = env.reset(); prev = np.zeros(4); t_next = time.perf_counter(); last_tgt = time.time()
    best = 9.0; best_t = tip_t = time.time()
    feet = [env.m.geom(f"foot_{k}").id for k in ["fl", "fr", "bl", "br"]]
    while S.running:
        now = time.perf_counter()
        if now < t_next: time.sleep(t_next - now); continue
        t_next += 0.02 / SIM_SPEED
        if now - t_next > 0.2: t_next = now
        with S.lock:
            env.tilt = S.tilt.copy(); paused = S.paused
            if S.reset: S.reset = False; obs, _ = env.reset()
        if paused: best_t = tip_t = time.time(); continue
        obs, _, fell, _, _ = env.step(pol(obs) if pol else env.action_space.sample())
        R0, _ = env.palm_frame(); upright = (R0.T @ env.d.xmat[env.torso].reshape(3, 3))[2, 2]
        dist = env.target_dist()
        if dist < best - 0.03: best = dist; best_t = time.time()
        if upright > 0.6: tip_t = time.time()
        if dist < 0.12: best = dist; best_t = time.time()
        if fell or time.time() - tip_t > 1.0 or time.time() - best_t > 2.5:
            loc = env.torso_local()[:2]; tgt = env.target.copy()
            if not fell: loc = loc + 0.4 * (tgt - loc)
            loc = np.clip(loc, -0.5, 0.5)
            obs, _ = env.reset(); env.d.qpos[0:2] = loc; env.target = tgt
            mujoco.mj_forward(env.m, env.d); obs = env.obs()
            best = env.target_dist(); best_t = tip_t = time.time()
        with S.lock: point = None if S.point is None else S.point.copy()
        if point is not None:
            if np.linalg.norm(point - env.target) > 0.1: best = 9.0; best_t = time.time()
            env.target = point; last_tgt = time.time()
        elif time.time() - last_tgt > TARGET_EVERY:
            env.new_target(); env.prev_dist = env.target_dist(); last_tgt = time.time()
            best = 9.0; best_t = time.time()
        R, p = env.palm_frame(); c = env.foot_contacts(); events = []
        for k in range(4):
            if c[k] and not prev[k]:
                fp = R.T @ (env.d.geom_xpos[feet[k]] - p)
                r_, c_ = zone_of(fp[0], fp[1]); glove.step(ZONE_TO_CHANNEL[r_][c_])
                events.append(fp[:2].copy())
        prev = c
        with S.lock:
            S.snap = (env.d.geom_xpos.copy(), env.d.geom_xmat.copy(), R.copy(), p.copy(),
                      env.target.copy(), c.copy())
            S.steps += [(e, time.time()) for e in events]

def sample_particles(m, n):
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != m.body("palm").id]
    vols = []
    for g in geoms:
        r = m.geom_size[g][0]
        vols.append(r ** 2 * (2 * m.geom_size[g][1] + r) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 2 * r ** 3)
    vols = np.array(vols) / np.sum(vols)
    G = np.random.choice(geoms, n, p=vols); L = np.zeros((n, 3))
    for i, g in enumerate(G):
        r = m.geom_size[g][0]; v = np.random.normal(size=3); v /= np.linalg.norm(v)
        v *= r * np.random.uniform(0.3, 1.0) ** 0.5
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            v[2] += np.random.uniform(-1, 1) * m.geom_size[g][1]
        L[i] = v
    return G, L

def main():
    env = LiveEnv()
    pol = Policy("policy.npz") if os.path.exists("policy.npz") else None
    glove = Glove(); S = Shared()
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(cam)
    if cam == 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    for _ in range(50):
        ok, test = cap.read()
        if ok: break
        time.sleep(0.1)
    if not ok:
        print(f"Camera {cam} opened but sent no picture. Lock the iPhone, set it in landscape, then try again."); return
    print(f"Using camera {cam}: {test.shape[1]}x{test.shape[0]}")

    def on_result(res, img, ts):
        with S.lock:
            if res.hand_landmarks:
                S.landmarks = [np.array([(p.x, p.y) for p in hl]) for hl in res.hand_landmarks]
                S.world = [np.array([[p.x, p.y, p.z] for p in hw]) for hw in res.hand_world_landmarks]
                S.lm_time = time.time()
            else: S.landmarks = None
    tracker = mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM, num_hands=2, result_callback=on_result,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))

    threading.Thread(target=camera_thread, args=(S, cap), daemon=True).start()
    threading.Thread(target=sim_thread, args=(S, env, pol, glove), daemon=True).start()

    G, L = sample_particles(env.m, N_PARTICLES)
    bright = np.random.uniform(0.4, 1.0, N_PARTICLES)
    pos = None; vel = np.zeros((N_PARTICLES, 2)); mode = "spider"
    rest = None; tilt_s = np.zeros(2); closed = False; pts_s = None; point_s = None; last_point_t = 0.0
    last_palm_t = 0.0; n_hands = 0
    t0 = time.time(); last_ts = -1; last_fid = -1; last_frame_t = time.time(); ripples = []
    while True:
        with S.lock:
            frame = None if S.frame is None or S.fid == last_fid else S.frame.copy()
            last_fid = S.fid
            lms = S.landmarks; W3 = S.world; snap = S.snap
            new_steps, S.steps = S.steps, []
        if frame is None: time.sleep(0.003); continue
        h, w = frame.shape[:2]
        ts = int((time.time() - t0) * 1000)
        if ts > last_ts:
            tracker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts); last_ts = ts
        dt = min(0.05, time.time() - last_frame_t); last_frame_t = time.time()

        point_scr = None; use_palm = False
        n_hands = 0 if lms is None else len(lms)
        if lms is not None:
            hands = [l * [w, h] for l in lms]
            sc = [pointing_score(hh) for hh in hands]
            if len(hands) == 2:
                pi = int(np.argmax(sc)); palm_i = 1 - pi
                if sc[pi] > 0: point_scr = hands[pi][8]
                use_palm = True
            elif sc[0] > 0.15 and pts_s is not None and time.time() - last_palm_t < 1.0:
                point_scr = hands[0][8]
            else:
                palm_i = 0; use_palm = True
        if use_palm:
            pts = hands[palm_i]; W3 = W3[palm_i]; last_palm_t = time.time()
            pts_s = pts if pts_s is None else 0.5 * pts_s + 0.5 * pts
            a = W3[9] - W3[0]; a /= np.linalg.norm(a); b = W3[5] - W3[17]; b /= np.linalg.norm(b)
            cur = np.array([np.arcsin(np.clip(b[2], -1, 1)), np.arcsin(np.clip(a[2], -1, 1))])
            if rest is None: rest = cur.copy()
            raw = (cur - rest) * TILT_GAIN * np.array([FLIP_ROLL, FLIP_PITCH])
            raw = np.sign(raw) * np.maximum(np.abs(raw) - DEADZONE, 0)
            tilt_s = 0.7 * tilt_s + 0.3 * np.clip(raw, -MAX_TILT, MAX_TILT)
            palm_len = np.linalg.norm(pts[9] - pts[0]) + 1e-6
            ratio = np.mean([np.linalg.norm(pts[i] - pts[0]) for i in (8, 12, 16, 20)]) / palm_len
            if not closed and ratio < 1.3: closed = True
            elif closed and ratio > 1.6: closed = False
        with S.lock:
            S.tilt = tilt_s; S.paused = closed
            if mode == "swarm" and not closed: S.reset = True

        if pts_s is not None:
            cen = pts_s[[0, 5, 9, 13, 17]].mean(0)
            ex = (pts_s[9] - pts_s[0]) / (2 * HALF) * 1.1; ey = (pts_s[5] - pts_s[17]) / (2 * HALF) * 1.1
            Sz = max(np.linalg.norm(ex), 40.0)
            proj = lambda q: cen + q[..., 0:1] * ex + q[..., 1:2] * ey + q[..., 2:3] * np.array([0, -0.6 * Sz])
            pointed = None
            if point_scr is not None:
                q = np.linalg.solve(np.stack([ex, ey], 1), point_scr - cen)
                if np.all(np.abs(q) < HALF * 1.6):
                    q = q / MOVE_GAIN; r = np.linalg.norm(q); pointed = q * min(1.0, 0.55 / (r + 1e-6))
            if pointed is not None:
                point_s = pointed if point_s is None else 0.6 * point_s + 0.4 * pointed
                last_point_t = time.time()
            elif time.time() - last_point_t > 1.5:
                point_s = None
            with S.lock: S.point = None if closed else point_s

            if closed and mode == "spider" and pos is not None:
                mode = "swarm"
                d = pos - cen; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
                vel = d * np.random.uniform(300, 900, (N_PARTICLES, 1)) + np.random.normal(0, 150, (N_PARTICLES, 2))
            elif not closed and mode == "swarm":
                mode = "spider"

            if mode == "spider" and snap is not None:
                gx, gm, R, p, tgt, contact = snap
                world = gx[G] + np.einsum("nij,nj->ni", gm[G].reshape(-1, 3, 3), L)
                local = (world - p) @ R
                tor = local.mean(0, keepdims=True)
                tor_g = tor * np.array([MOVE_GAIN, MOVE_GAIN, 1.0])
                target = proj(tor_g) + (proj(local) - proj(tor)) * CREATURE_SCALE
                if pos is None: pos = target.copy()
                pos += (target - pos) * min(1.0, 14 * dt) + vel * dt
                vel *= 0.85
                pos += np.random.normal(0, 0.6, pos.shape)
            elif mode == "swarm" and pos is not None:
                d = pos - cen; dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
                n = d / dist; tang = np.stack([-n[:, 1], n[:, 0]], 1)
                ring = 1.3 * np.linalg.norm(pts_s[9] - pts_s[0])
                acc = -n * (dist - ring) * 6 + tang * 500 + np.random.normal(0, 120, d.shape)
                vel = vel * (1 - 1.5 * dt) + acc * dt
                pos += vel * dt

            if pos is not None:
                layer = np.zeros_like(frame)
                P = pos.astype(int)
                ok = (P[:, 0] >= 1) & (P[:, 0] < w - 1) & (P[:, 1] >= 1) & (P[:, 1] < h - 1)
                cols = (np.array(COLOR)[None, :] * bright[ok, None]).astype(np.uint8)
                layer[P[ok, 1], P[ok, 0]] = cols
                layer = cv2.dilate(layer, np.ones((2, 2), np.uint8))
                small = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (w, h)).astype(np.float32) * 2.2
                frame = cv2.add(frame, np.clip(glow, 0, 255).astype(np.uint8))
                frame = cv2.add(frame, layer)
            now = time.time()
            ripples += [(e, now) for e, _ in new_steps]
            ripples = [(e, t) for e, t in ripples if now - t < 0.35]
            if point_s is None and mode == "spider" and snap is not None:
                tg = snap[4]
                c = tuple(int(v) for v in proj(np.array([tg[0] * MOVE_GAIN, tg[1] * MOVE_GAIN, 0.0])))
                cv2.circle(frame, c, int(0.04 * Sz), (200, 160, 220), 1, cv2.LINE_AA)
            if point_s is not None and mode == "spider":
                c = tuple(int(v) for v in proj(np.array([point_s[0] * MOVE_GAIN, point_s[1] * MOVE_GAIN, 0.0])))
                pulse = 0.5 + 0.5 * np.sin(now * 8)
                cv2.circle(frame, c, int((0.06 + 0.03 * pulse) * Sz), (255, 230, 255), 2, cv2.LINE_AA)
            if mode == "spider":
                for e, t in ripples:
                    age = (now - t) / 0.35
                    c = tuple(int(v) for v in proj(np.array([e[0] * MOVE_GAIN, e[1] * MOVE_GAIN, 0.0])))
                    cv2.circle(frame, c, int((0.05 + 0.25 * age) * Sz), (255, 190, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, "tilt %+.0f %+.0f deg" % tuple(np.degrees(tilt_s)), (10, h - 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, "hands seen: %d   pointing: %s" % (n_hands, "YES" if point_scr is not None else "no"), (10, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if point_scr is not None else (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, "c calibrate | r reset | q quit | fist = burst", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow("Palmwalker", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if k == ord("c") and lms is not None: rest = cur.copy()
        if k == ord("r"):
            with S.lock: S.reset = True
    S.running = False; time.sleep(0.1); cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
