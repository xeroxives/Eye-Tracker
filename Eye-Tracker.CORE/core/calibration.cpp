#include "core/calibration.h"
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include "core/geometry.h"
namespace gaze {
    cv::Point2f CalibrationSession::target(int i, cv::Size s){
      const float n[3]={0.05f,0.5f,0.95f};
      return {n[i%3]*s.width, n[i/3]*s.height};
    }
    bool CalibrationSession::feed(const Features& f, cv::Point2f comp, bool poseOk){
      if(!act) return false;
      if(f.iris && f.ear<0.15f) return false;              // моргание
      if(dwell<15){ dwell++; return false; }               // 0.5 с на фиксацию
      buf.push_back({f.f,comp,f.faceCenter,f.ipd,f.ear,poseOk});
      if(buf.size()<45) return false;
      cv::Point2f med(0,0); for(auto& s:buf) med+=s.f; med*=1.f/buf.size();
      std::sort(buf.begin(),buf.end(),[&](const S&a,const S&b){ return cv::norm(a.f-med)<cv::norm(b.f-med); });
      size_t keep=buf.size()*4/5;
      S a{}; int pc=0;
      for(size_t i=0;i<keep;i++){ a.f+=buf[i].f; a.comp+=buf[i].comp; a.face+=buf[i].face;
        a.ipd+=buf[i].ipd; a.ear+=buf[i].ear; pc+=buf[i].pose; }
      float inv=1.f/keep;
      a.f*=inv; a.comp*=inv; a.face*=inv; a.ipd*=inv; a.ear*=inv; a.pose=pc>(int)keep*7/10;
      agg[order[idx]]=a;
      buf.clear(); dwell=0; idx++;
      if(idx<9) return false;
      fit(); act=false; return true;
    }
    void CalibrationSession::fit() {
        std::vector<cv::Point2f> srcF, dst, srcC, dstC;
        for (int i = 0; i < 9; i++) {
            srcF.push_back(agg[i].f); dst.push_back(target(i, screen));
            out.ipdMap[i] = agg[i].ipd;
            if (agg[i].pose) { srcC.push_back(agg[i].comp); dstC.push_back(target(i, screen)); }
        }
        cv::Point2f mn = srcF[0], mx = srcF[0];
        for (auto& p : srcF) {
            mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y);
            mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y);
        }
        float sx = mx.x - mn.x, sy = mx.y - mn.y;
        GLOG("calib feature span: %.4f x %.4f", sx, sy);
        if (sx < 0.03f || sy < 0.02f) {
            GLOG("CALIBRATION REJECTED: feature span too small (proxy mode / no iris model)");
            out.present = false; return;
        }
        cv::Mat H = cv::findHomography(srcF, dst, 0);
        if (H.empty()) { GLOG("homography failed"); out.present = false; return; }
        cv::Mat Hr = srcC.size() >= 6 ? cv::findHomography(srcC, dstC, 0) : cv::Mat::eye(3, 3, CV_64F);
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { out.Hs(r, c) = H.at<double>(r, c); out.Hr(r, c) = Hr.at<double>(r, c); }
        double err = 0;
        for (int i = 0; i < 9; i++) err += cv::norm(applyH(out.Hs, srcF[i]) - dst[i]);
        GLOG("calib fit error: %.1f px (H_res points=%zu)", err / 9.0, srcC.size());
        out.fAnchor = agg[4].f; out.refFace = agg[4].face; out.earBase = agg[4].ear; out.present = true;
    }
}