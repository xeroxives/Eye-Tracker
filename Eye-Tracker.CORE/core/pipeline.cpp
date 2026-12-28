#include "core/pipeline.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace gaze {
Pipeline::Pipeline(Config cc, std::string p, Shm& s) : c(std::move(cc)), path(std::move(p)), shm(s) {}

bool Pipeline::start(bool debug, const std::string& csvFile){
  csvPath=csvFile; dbg=debug;
  if(!cap.open(c.cam)){ GLOG("camera %d busy/absent", c.cam.device); return false; }
  if(!inf.init(c)) return false;
  if(!c.calib.present) GLOG("NO CALIBRATION: press 'c' in debug window");
  if(debug) prev.alloc(960,540);
  if(!csvPath.empty()) csv.start(csvPath);
  cap.start(); run=true;
  th=std::thread([this]{ loop(); });
  return true;
}
void Pipeline::stop(){
  run=false; if(th.joinable()) th.join();
  cap.stop(); csv.stop();
  Sample s; shm.publish(s,0,0); shm.state(ST_STOPPED);
}
void Pipeline::loop() {
    shm.state(ST_RUNNING);
    ema.mincutoff = 2.0 * c.alpha;        // alpha 0.35 -> 0.7 Гц на фиксации
    ema.beta = 0.02;
    uint64_t id = 0; int64_t prevTs = 0, fpsT0 = nowNs(); int fpsCnt = 0, cnt = 0;
    cv::Point2f fSm{ 0,0 }; bool fSmInit = false;
    while (run) {
        int32_t arg = 0; uint32_t cmd = shm.poll(arg);
        if (cmd == CMD_START_CALIB) { cal.start(c.screen); shm.state(ST_CALIBRATING); shm.ack(1); }
        else if (cmd == CMD_SHUTDOWN) { shm.ack(1); run = false; break; }
        if (wantCal.exchange(false)) { cal.start(c.screen); shm.state(ST_CALIBRATING); }

        const Frame* f = cap.latest();
        if (!f) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }
        cv::Mat frame = f->img.clone();
        int64_t t0 = nowNs();
        Landmarks lm; bool ok = inf.run(frame, c.cam.roll, lm);
        double infMs = (nowNs() - t0) / 1e6;
        double dt = prevTs ? (f->ts - prevTs) / 1e9 : 1.0 / 30; prevTs = f->ts;

        Sample s; s.ts = f->ts; s.frame = ++id;
        Features ft{}; bool blink = false;
        if (ok) {
            ft = extract(lm);
            blink = ft.iris && c.calib.present && ft.ear < 0.6f * c.calib.earBase;
        }
        if (ok && !blink) {
            if (!fSmInit) { fSm = ft.f; fSmInit = true; }
            else fSm = fSm * 0.6f + ft.f * 0.4f;
            ft.f = fSm;
            if (c.pnp && ft.iris) solvePose(ft, c.cam, pose);
            float k = depthK(ft.ipd, lastPt, c); kEma = kEma * 0.8f + k * 0.2f;
            if (cal.active()) {
                cv::Point2f comp(0, 0);
                bool pok = projectComp(ft, pose, c, comp, false);
                if (cal.feed(ft, comp, pok)) {
                    Calibration r = cal.result();
                    if (r.present) { c.calib = r; Config::saveCalib(path, c.calib); ema.reset(); fSmInit = false; GLOG("calibration saved"); }
                    else GLOG("calibration rejected - previous kept");
                    shm.state(ST_RUNNING);
                }
                s.valid = false; s.conf = lm.conf; s.status = HP_OK;
            }
            else if (!c.calib.present) {
                s.valid = false; s.status = HP_NO_CALIB; s.conf = lm.conf;
            }
            else {
                cv::Point2f pt; bool done = false;
                if (c.transComp && ft.iris && pose.valid) done = projectComp(ft, pose, c, pt, true);
                if (!done) {
                    if (c.fallback && c.transComp && ft.iris) { pt = fallbackProj(ft, kEma, c); s.status = HP_FALLBACK; s.flags |= F_FALLBACK_ACTIVE; }
                    else { pt = projectStatic(ft, kEma, c); s.status = HP_OK; }
                }
                pt.x = std::clamp(pt.x, 0.f, (float)c.screen.width - 1);
                pt.y = std::clamp(pt.y, 0.f, (float)c.screen.height - 1);
                pt = ema.step(pt, dt); lastPt = pt;
                s.x = pt.x; s.y = pt.y; s.conf = lm.conf; s.ipd = ft.ipd;
                s.valid = lm.conf >= c.confThr;
            }
            if (c.depthComp) s.flags |= F_DEPTH_COMP;
            if (c.transComp) s.flags |= F_TRANS_COMP;
        }
        else {
            { std::lock_guard<std::mutex> lk(mtx); s = lastS; }
            s.valid = false; s.status = HP_LOST; s.conf *= 0.9f; s.ts = f->ts; s.frame = id;
        }

        if (dbg) {
            Frame& pv = prev.write();
            cv::resize(frame, pv.img, cv::Size(960, 540));
            float sx = 960.f / frame.cols, sy = 540.f / frame.rows;
            if (ok) {
                cv::rectangle(pv.img, cv::Rect((int)(lm.box.x * sx), (int)(lm.box.y * sy),
                    (int)(lm.box.width * sx), (int)(lm.box.height * sy)), { 255,120,0 }, 1);
                if (ft.iris) {
                    cv::circle(pv.img, cv::Point(ft.irisL.x * sx, ft.irisL.y * sy), 3, { 0,255,0 }, -1);
                    cv::circle(pv.img, cv::Point(ft.irisR.x * sx, ft.irisR.y * sy), 3, { 0,255,0 }, -1);
                }
            }
            else cv::putText(pv.img, "NO FACE", { 10,70 }, cv::FONT_HERSHEY_SIMPLEX, 1.0, { 0,0,255 }, 2);
            pv.id = ++prevId; prev.commit();
        }

        fpsCnt++;
        int64_t now = nowNs();
        if (now - fpsT0 > 1000000000LL) { fpsEma = fpsCnt * 1e9f / (float)(now - fpsT0); fpsCnt = 0; fpsT0 = now; }
        s.fps = fpsEma;                                  // честная частота обработки
        s.latency = (float)((now - f->ts) / 1e6);            // захват -> публикация
        if ((++cnt % 60) == 0) GLOG("fps=%.1f lat=%.1f inf=%.1f face=%d", (double)fpsEma, s.latency, infMs, (int)ok);

        { std::lock_guard<std::mutex> lk(mtx); lastS = s; }
        shm.publish(s, (uint32_t)cal.progress(), (uint32_t)cal.point());
        if (!csvPath.empty()) csv.push(s);
    }
}
cv::Mat Pipeline::preview(){ const Frame* f=prev.read(); return f?f->img.clone():cv::Mat(); }
Sample Pipeline::last(){ std::lock_guard<std::mutex> lk(mtx); return lastS; }
bool Pipeline::calActive(){ return cal.active(); }
int Pipeline::calPoint(){ return cal.point(); }
int Pipeline::calProgress(){ return cal.progress(); }
}