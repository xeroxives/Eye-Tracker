#pragma once
#include "core/types.h"
#include "core/geometry.h"
#include <algorithm>

namespace gaze {
Features extract(const Landmarks& lm);
bool solvePose(const Features& f, const CameraCfg& cam, Pose& io);
cv::Point2f projectStatic(const Features& f, float k, const Config& c);
bool projectComp(const Features& f, const Pose& p, const Config& c, cv::Point2f& out, bool residual=true);
cv::Point2f fallbackProj(const Features& f, float k, const Config& c);
float depthK(float ipd, cv::Point2f lastScreen, const Config& c);
struct Ema {
  cv::Point2f p{}; bool init=false;
  cv::Point2f step(cv::Point2f x, float a){
    if(!init){ p=x; init=true; return x; }
    cv::Point2f d=x-p; float n=(float)cv::norm(d);
    if(n>250.f) x=p+d*(250.f/n);
    p=p+(x-p)*a; return p;
  }
  void reset(){ init=false; }
};
struct OneEuro {
    double mincutoff = 0.7, beta = 0.02, dcutoff = 1.0;
    bool init = false; cv::Point2f xPrev{}, dxPrev{};
    static double a(double cutoff, double dt) { double tau = 1.0 / (2 * CV_PI * cutoff); return 1.0 / (1.0 + tau / dt); }
    cv::Point2f step(cv::Point2f x, double dt) {
        dt = std::clamp(dt, 0.005, 0.2);
        if (!init) { init = true; xPrev = x; dxPrev = { 0,0 }; return x; }
        cv::Point2f dx = (x - xPrev) * (float)(1.0 / dt);
        cv::Point2f dxH = dxPrev + (dx - dxPrev) * (float)a(dcutoff, dt);
        double cutoff = mincutoff + beta * cv::norm(dxH);
        cv::Point2f xH = xPrev + (x - xPrev) * (float)a(cutoff, dt);
        xPrev = xH; dxPrev = dxH; return xH;
    }
    void reset() { init = false; }
};
}