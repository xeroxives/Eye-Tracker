#include "core/pipeline.h"
#include "core/orientation.h"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <string>
#include <cstdlib>
#include "core/shm.h"

using namespace gaze;

int camOverride = -1;
bool wantSnap = false;

static const char* stName(uint32_t s) {
    switch (s) {
    case HP_OK:return "OK"; case HP_FALLBACK:return "FALLBACK";
    case HP_LOST:return "LOST"; case HP_NO_CALIB:return "NO_CALIB"; default:return "?";
    }
}

// ---------- selftest ----------
static int selftest() {
    int fail = 0;
    auto chk = [&](bool ok, const char* n) { printf("%-42s %s\n", n, ok ? "OK" : "FAIL"); if (!ok) fail++; };
    bool ok = true;
    for (int roll = 0; roll < 360; roll += 45) {
        Orient o = makeOrient(cv::Size(200, 200), roll);
        cv::Point2f p(37, 81), b = apply(o.inv, apply(o.fwd, p));
        ok &= std::abs(b.x - p.x) < 0.01f && std::abs(b.y - p.y) < 0.01f;
    }
    chk(ok, "orientation roundtrip 0..315");
    auto h = applyH(cv::Matx33d::eye(), { 123,456 });
    chk(std::abs(h.x - 123) < 1e-3 && std::abs(h.y - 456) < 1e-3, "homography identity");
    Ema e; e.step({ 0,0 }, 0.5f); auto q = e.step({ 100,0 }, 0.5f);
    chk(std::abs(q.x - 50) < 1e-3, "EMA step response");

    Config c; c.calib.present = true;
    Mount m = mountFor(c.cam.placement, c.screen, c.dpi);
    cv::Size2d mm = screenMM(c.screen, c.dpi);
    cv::Vec3d P(100, -40, 0);
    auto poseFor = [&](cv::Vec3d E, Features& f) {
        cv::Vec3d D = P - E; D /= cv::norm(D);
        cv::Matx33d Rx180{ 1,0,0, 0,-1,0, 0,0,-1 };
        Pose ps; ps.valid = true; ps.R = m.R.t() * Rx180;
        cv::Vec3d eT(0, 32.7, -26), eC = m.R.t() * (E - m.t);
        ps.t = eC - ps.R * eT;
        f.iris = true; f.f = { (float)(D[0] / (-D[2]) / 5.0),(float)(D[1] / (-D[2]) / 5.0) };
        return ps;
        };
    Features f1, f2; cv::Point2f o1, o2;
    bool r1 = projectComp(f1, poseFor({ 50,30,600 }, f1), c, o1, true);
    bool r2 = projectComp(f2, poseFor({ 150,80,600 }, f2), c, o2, true);
    float u = (float)((P[0] / mm.width + 0.5) * c.screen.width), v = (float)((0.5 - P[1] / mm.height) * c.screen.height);
    chk(r1 && r2 && std::abs(o1.x - u) < 0.5f && std::abs(o1.y - v) < 0.5f, "comp: ray hits known target");
    chk(r1 && r2 && std::abs(o1.x - o2.x) < 0.5f && std::abs(o1.y - o2.y) < 0.5f, "comp: head translation invariant");
    printf(fail ? "\nSELFTEST FAILED (%d)\n" : "\nSELFTEST PASSED\n", fail);
    return fail ? 1 : 0;
}
static int snap(const Config& c) {
    Capture cap;
    if (!cap.open(c.cam)) { std::printf("camera open FAILED (index %d)\n", c.cam.device); return 1; }
    std::printf("camera opened: %dx%d\n", cap.size.width, cap.size.height);
    cap.start();
    cv::Mat frame;
    for (int i = 0; i < 90; i++) {
        const Frame* f = cap.latest();
        if (f) frame = f->img.clone();
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    cap.stop();
    if (frame.empty()) { std::printf("NO FRAMES from camera\n"); return 1; }
    cv::imwrite("frame.png", frame);
    std::printf("frame %dx%d mean=%.1f -> frame.png\n", frame.cols, frame.rows, cv::mean(frame)[0]);
    Inference inf;
    if (!inf.init(c)) { std::printf("detector init FAILED\n"); return 1; }
    Landmarks lm;
    bool ok = inf.run(frame, c.cam.roll, lm);
    std::printf("detect: ok=%d face=%d conf=%.3f iris=%d box=%.0f,%.0f %.0fx%.0f\n",
        (int)ok, (int)lm.face, lm.conf, (int)lm.iris, lm.box.x, lm.box.y, lm.box.width, lm.box.height);
    return 0;
}
static int listCameras() {
    for (int i = 0; i < 8; i++) {
        cv::VideoCapture c(i, cv::CAP_DSHOW);
        if (!c.isOpened()) { std::printf("camera %d: -\n", i); continue; }
        int w = (int)c.get(cv::CAP_PROP_FRAME_WIDTH), h = (int)c.get(cv::CAP_PROP_FRAME_HEIGHT);
        double fps = c.get(cv::CAP_PROP_FPS);
        cv::Mat f;
        for (int k = 0; k < 15; k++) c.read(f);      // прогрев: первые кадры часто тёмные
        char name[64]; std::snprintf(name, sizeof(name), "cam%d.png", i);
        if (!f.empty()) cv::imwrite(name, f);
        std::printf("camera %d: %dx%d @%.0f fps mean=%.1f -> %s\n",
            i, w, h, fps, f.empty() ? 0.0 : cv::mean(f)[0], name);
        c.release();
    }
    return 0;
}
int main(int argc, char** argv) {
    std::string cfgPath = "config.json", csvPath;
    bool debug = false, headless = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) cfgPath = argv[++i];
        else if (a == "--log" && i + 1 < argc) csvPath = argv[++i];
        else if (a == "--camera" && i + 1 < argc) camOverride = std::atoi(argv[++i]);
        else if (a == "--debug") debug = true;
        else if (a == "--headless") headless = true;
        else if (a == "--selftest") return selftest();
        else if (a == "--monitor") return monitorShm();
        else if (a == "--snap") return snap(Config::load(cfgPath));
        else if (a == "--snap") wantSnap = true;
        else if (a == "--list-cameras") return listCameras();
    }
    
    Config cfg;
    try { cfg = Config::load(cfgPath); }
    catch (const std::exception& e) { GLOG("config error: %s", e.what()); return 2; }
    if (camOverride >= 0) { cfg.cam.device = camOverride; GLOG("camera override -> %d", camOverride); }
    if (wantSnap) return snap(cfg);
    Shm shm;
    if (!shm.create(cfg)) return 3;
    Pipeline p(cfg, cfgPath, shm);
    if (!p.start(debug, csvPath)) return 4;
    GLOG("engine started (shm=%s, debug=%d)", GAZE_SHM_NAME, (int)debug);

    if (debug && !headless) {
        cv::namedWindow("gaze", cv::WINDOW_NORMAL);
        cv::namedWindow("screen", cv::WINDOW_NORMAL); cv::resizeWindow("screen", 640, 360);
        bool calWin = false;
        while (p.running()) {
            cv::Mat img = p.preview(); Sample s = p.last();
            if (!img.empty()) {
                char hud[256];
                snprintf(hud, sizeof(hud), "fps %.1f  lat %.1fms  conf %.2f  %s  depth:%s",
                    s.fps, s.latency, s.conf, stName(s.status), cfg.depthComp ? "ON" : "OFF");
                cv::putText(img, hud, { 10,25 }, cv::FONT_HERSHEY_SIMPLEX, 0.6, { 0,255,255 }, 2);
                cv::putText(img, "c=calibrate  r=reset  q=quit", { 10,520 }, cv::FONT_HERSHEY_SIMPLEX, 0.5, { 200,200,200 }, 1);
                cv::imshow("gaze", img);
            }
            cv::Mat scr(360, 640, CV_8UC3, { 20,20,20 });
            if (s.valid) cv::circle(scr, { (int)(s.x / cfg.screen.width * 640),(int)(s.y / cfg.screen.height * 360) }, 8, { 0,255,120 }, -1);
            cv::imshow("screen", scr);
            if (p.calActive()) {
                if (!calWin) {
                    cv::namedWindow("calib", cv::WINDOW_NORMAL);
                    cv::setWindowProperty("calib", cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
                    calWin = true;
                }
                cv::Mat canvas(cfg.screen.height, cfg.screen.width, CV_8UC3, { 0,0,0 });
                cv::Point2f t = CalibrationSession::target(p.calPoint(), cfg.screen);
                cv::circle(canvas, t, 18, { 0,0,255 }, -1); cv::circle(canvas, t, 4, { 255,255,255 }, -1);
                char txt[128]; snprintf(txt, sizeof(txt), "LOOK AT THE DOT   %d/45", p.calProgress());
                cv::putText(canvas, txt, { 40,cfg.screen.height - 40 }, cv::FONT_HERSHEY_SIMPLEX, 0.5, { 255,255,255 }, 2);
                cv::imshow("calib", canvas);
            }
            else if (calWin) { cv::destroyWindow("calib"); calWin = false; }
            int k = cv::waitKey(1) & 0xFF;
            if (k == 'q') break;
            if (k == 'c') p.calibrate();
            if (k == 'r') p.resetEma();
        }
    }
    else {
        while (p.running()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    p.stop();
    GLOG("shutdown complete");
    return 0;
}