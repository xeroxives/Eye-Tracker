#pragma once
#include "types.h"
//#include <opencv4/videoio.hpp>
#include <../opencv4/opencv2/videoio.hpp>
#include <atomic>
#include <thread>
#include <chrono>

namespace gaze {
    struct Frame { cv::Mat img; int64_t ts = 0; uint64_t id = 0; };

    // Тройной буфер: писатель не ждёт, читатель всегда получает свежайший кадр.
    class LatestFrame {
        std::array<Frame, 3> b;
        std::atomic<int> latest{ 1 };
        int w = 0, r = 2; uint64_t seen = 0;
    public:
        void alloc(int W, int H) { for (auto& f : b) f.img.create(H, W, CV_8UC3); }
        Frame& write() { return b[w]; }
        void commit() { w = latest.exchange(w, std::memory_order_acq_rel); }
        const Frame* read() {
            r = latest.exchange(r, std::memory_order_acq_rel);
            if (b[r].id == 0 || b[r].id == seen) return nullptr;
            seen = b[r].id; return &b[r];
        }
    };

    class Capture {
        cv::VideoCapture cap;
        LatestFrame buf;
        std::thread th;
        std::atomic<bool> run{ false };
        std::atomic<uint64_t> id{ 0 };
    public:
        cv::Size size{};
        bool open(const CameraCfg& c) {
            if (!cap.open(c.device, cv::CAP_MSMF) && !cap.open(c.device, cv::CAP_DSHOW)) return false;
            cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            cap.set(cv::CAP_PROP_FRAME_WIDTH, c.res.width);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, c.res.height);
            cap.set(cv::CAP_PROP_FPS, c.fps);
            cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
            int W = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH), H = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
            if (W <= 0 || H <= 0) { W = c.res.width; H = c.res.height; }
            if (W != c.res.width || H != c.res.height) GLOG("camera gave %dx%d (requested %dx%d)", W, H, c.res.width, c.res.height);
            size = { W,H }; buf.alloc(W, H);
            return true;
        }
        void start() {
            run = true;
            th = std::thread([this] {
                while (run) {
                    Frame& f = buf.write();
                    if (!cap.read(f.img)) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
                    f.ts = nowNs(); f.id = ++id; buf.commit();
                }
                });
        }
        void stop() { run = false; if (th.joinable()) th.join(); if (cap.isOpened()) cap.release(); }
        const Frame* latest() { return buf.read(); }
        ~Capture() { stop(); }
    };
}