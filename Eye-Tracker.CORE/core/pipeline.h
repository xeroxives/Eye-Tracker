#pragma once
#define _CRT_SECURE_NO_WARNINGS
#include "core/capture.h"
#include "core/inference.h"
#include "core/gaze_math.h"
#include "core/calibration.h"
#include "core/shm.h"
#include <mutex>

namespace gaze {
class CsvLog {
    struct Row { int64_t ts; float x, y, conf, lat, ipd; uint32_t st, valid; };
  std::array<Row,4096> q{};
  std::atomic<size_t> head{0}, tail{0};
  std::thread th; std::atomic<bool> run{false}; FILE* f=nullptr;
public:
  bool start(const std::string& p){
    f=fopen(p.c_str(),"w"); if(!f) return false;
    fprintf(f, "ts_ns,x_px,y_px,conf,latency_ms,ipd_px,status,valid\n");
    run=true;
    th=std::thread([this]{
      while(run || head.load()!=tail.load()){
        size_t t=tail.load(std::memory_order_acquire);
        if(t==head.load(std::memory_order_acquire)){ std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        const Row& r=q[t%4096];
        fprintf(f, "%lld,%.2f,%.2f,%.3f,%.2f,%.2f,%u,%u\n",
            (long long)r.ts, r.x, r.y, r.conf, r.lat, r.ipd, r.st, r.valid);
        tail.store(t+1,std::memory_order_release);
        if(t%64==0) fflush(f);
      }
      fflush(f); fclose(f);
    });
    return true;
  }
  void push(const Sample& s){
    size_t h=head.load(std::memory_order_relaxed);
    if(h-tail.load(std::memory_order_acquire)>=4096) return;
    q[h % 4096] = { s.ts,s.x,s.y,s.conf,s.latency,s.ipd,s.status,(uint32_t)s.valid };
    head.store(h+1,std::memory_order_release);
  }
  void stop(){ run=false; if(th.joinable()) th.join(); }
  ~CsvLog(){ stop(); }
};

class Pipeline {
public:
  Pipeline(Config c, std::string p, Shm& s);
  bool start(bool debug, const std::string& csv);
  void stop();
  bool running() const { return run.load(); }
  void calibrate(){ wantCal=true; }
  void resetEma(){ ema.reset(); }
  cv::Mat preview();
  Sample last();
  bool calActive(); int calPoint(); int calProgress();
  const Config& cfg() const { return c; }
private:
  void loop();
  Config c; std::string path, csvPath; Shm& shm;
  Capture cap; Inference inf; CalibrationSession cal; OneEuro ema; Pose pose;
  std::thread th; std::atomic<bool> run{false}, dbg{false}, wantCal{false};
  CsvLog csv;
  float kEma=1, fpsEma=0;
  cv::Point2f lastPt{0,0};
  LatestFrame prev; std::atomic<uint64_t> prevId{0};
  Sample lastS; std::mutex mtx;
};
}