#pragma once
#include "core/types.h"
namespace gaze {
class CalibrationSession {
public:
  void start(cv::Size s){ screen=s; act=true; idx=0; dwell=0; buf.clear(); }
  bool feed(const Features& f, cv::Point2f comp, bool poseOk);
  bool active() const { return act; }
  int point() const { return order[std::min(idx,8)]; }
  int progress() const { return (int)buf.size(); }
  Calibration result() const { return out; }
  static cv::Point2f target(int i, cv::Size s);
private:
  struct S { cv::Point2f f{}, comp{}, face{}; float ipd=0, ear=0; bool pose=false; };
  bool act=false; int idx=0, dwell=0; cv::Size screen{};
  std::vector<S> buf; std::array<S,9> agg{}; Calibration out{};
  const int order[9]={4,0,2,6,8,1,3,5,7};
  void fit();
};
}