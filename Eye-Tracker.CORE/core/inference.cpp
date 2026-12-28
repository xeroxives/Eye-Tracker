#include "core/inference.h"
#include "core/orientation.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace gaze {
    static const int MS = 256;
    static cv::Rect2f sqAt(cv::Point2f c, float side, cv::Size b) {
        cv::Rect2f r(c.x - side * 0.5f, c.y - side * 0.5f, side, side);
        r &= cv::Rect2f(0, 0, (float)b.width, (float)b.height);
        return r;
    }
    bool Inference::init(const Config& c) {
        det = cv::FaceDetectorYN::create(c.detModel, "", cv::Size(320, 320), 0.6f, 0.3f, 1);
        if (det.empty()) { GLOG("detector model not loaded: %s", c.detModel.c_str()); return false; }
        if (!c.meshModel.empty()) {
            try {
                mesh = cv::dnn::readNetFromONNX(c.meshModel);
                mesh.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
                mesh.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
                hasMesh = true; GLOG("iris model loaded");
            }
            catch (const cv::Exception& e) { GLOG("iris model failed (%s) -> PROXY", e.what()); }
        }
        if (!hasMesh) GLOG("PROXY MODE");
        input.create(MS, MS, CV_8UC3);
        return true;
    }
    bool Inference::meshPass(const cv::Mat& frame, int roll, Landmarks& out) {
        cv::Rect2f sq = sqAt(roiC, roiS, frame.size());
        if (sq.width < 32 || sq.height < 32) return false;
        cv::Mat img = frame(cv::Rect((int)sq.x, (int)sq.y, (int)sq.width, (int)sq.height));
        Orient o = makeOrient(img.size(), roll, MS);
        cv::warpAffine(img, input, cv::Mat(o.fwd), cv::Size(MS, MS), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::cvtColor(input, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(rgb32, CV_32F, 1.0 / 255.0);
        int sz[4] = { 1,MS,MS,3 };
        blob = cv::Mat(4, sz, CV_32F, rgb32.data).clone();
        mesh.setInput(blob);
        std::vector<cv::Mat> outs; auto names = mesh.getUnconnectedOutLayersNames();
        mesh.forward(outs, names);
        cv::Mat L, F;
        for (auto& m : outs) { if (m.total() == 1434) L = m.reshape(1, 1); else if (m.total() == 1 && m.dims == 4) F = m; }
        float pres = F.empty() ? 1.f : 1.f / (1.f + std::exp(-F.ptr<float>()[0]));
        if (L.empty() || pres < 0.5f) return false;
        float mnx = 1e9f, mny = 1e9f, mxx = -1e9f, mxy = -1e9f;
        for (int i = 0; i < 478; i++) {
            cv::Point2f p(L.at<float>(i * 3), L.at<float>(i * 3 + 1));
            out.pts[i] = apply(o.inv, p) + cv::Point2f(sq.x, sq.y);
            mnx = std::min(mnx, out.pts[i].x); mny = std::min(mny, out.pts[i].y);
            mxx = std::max(mxx, out.pts[i].x); mxy = std::max(mxy, out.pts[i].y);
        }
        out.face = true; out.iris = true; out.conf = pres; out.box = { mnx,mny,mxx - mnx,mxy - mny };
        cv::Point2f c((mnx + mxx) * 0.5f, (mny + mxy) * 0.5f);
        float side = std::max(mxx - mnx, mxy - mny) * 1.5f;
        if (roiS <= 0) { roiC = c; roiS = side; }
        else { roiC = roiC * 0.7f + c * 0.3f; roiS = roiS * 0.85f + side * 0.15f; }
        return true;
    }
    bool Inference::run(const cv::Mat& frame, int roll, Landmarks& out) {
        out = Landmarks{};
        if (hasMesh && roiS > 0 && sinceDetect < 300) {
            if (meshPass(frame, roll, out)) { sinceDetect++; return true; }
            roiS = 0;
        }
        cv::Rect2f roi = roiS > 0 ? sqAt(roiC, roiS * 1.6f, frame.size())
            : cv::Rect2f(0, 0, (float)frame.cols, (float)frame.rows);
        if (roi.width < 40 || roi.height < 40) return false;
        cv::Mat img = frame(cv::Rect((int)roi.x, (int)roi.y, (int)roi.width, (int)roi.height));
        float ds = 1.f;
        if (img.cols > 640) { ds = 640.f / img.cols; cv::resize(img, small, cv::Size(), ds, ds, cv::INTER_AREA); }
        cv::Mat dimg = (ds < 1.f) ? small : img;
        det->setInputSize(dimg.size());
        cv::Mat faces; det->detect(dimg, faces);
        if (faces.empty()) { roiS = 0; sinceDetect = 999; return false; }
        int best = 0; float bs = -1;
        for (int i = 0; i < faces.rows; i++) if (faces.at<float>(i, 14) > bs) { bs = faces.at<float>(i, 14); best = i; }
        float* d = faces.ptr<float>(best);
        cv::Rect2f box(d[0] / ds + roi.x, d[1] / ds + roi.y, d[2] / ds, d[3] / ds);
        
        cv::Point2f c(box.x + box.width * 0.5f, box.y + box.height * 0.5f);
        float side = std::max(box.width, box.height) * 1.5f;
        if (roiS <= 0) { roiC = c; roiS = side; }
        else { roiC = roiC * 0.85f + c * 0.15f; roiS = roiS * 0.85f + side * 0.15f; }
        sinceDetect = 0;
        if (hasMesh && meshPass(frame, roll, out)) return true;
        out.face = true; out.conf = bs; out.box = box; out.iris = false;
        out.pts[468] = { d[4] / ds + roi.x,d[5] / ds + roi.y };
        out.pts[473] = { d[6] / ds + roi.x,d[7] / ds + roi.y };
        out.pts[1] = { d[8] / ds + roi.x,d[9] / ds + roi.y };
        out.pts[291] = { d[10] / ds + roi.x,d[11] / ds + roi.y };
        out.pts[61] = { d[12] / ds + roi.x,d[13] / ds + roi.y };
        out.pts[152] = { box.x + box.width * 0.5f,box.y + box.height };
        return true;
    }
}