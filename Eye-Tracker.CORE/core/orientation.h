#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace gaze {
    struct Orient { cv::Matx23f fwd, inv; };   // rawROI -> model192 и обратно
    inline cv::Point2f apply(const cv::Matx23f& m, cv::Point2f p){
      return {m(0,0)*p.x+m(0,1)*p.y+m(0,2), m(1,0)*p.x+m(1,1)*p.y+m(1,2)};
    }
    inline cv::Matx23d compose(const cv::Matx23d& a, const cv::Matx23d& b){
      cv::Matx23d r;
      for(int i=0;i<2;i++){
        r(i,0)=a(i,0)*b(0,0)+a(i,1)*b(1,0);
        r(i,1)=a(i,0)*b(0,1)+a(i,1)*b(1,1);
        r(i,2)=a(i,0)*b(0,2)+a(i,1)*b(1,2)+a(i,2);
      }
      return r;
    }
    // Камера повёрнута по часовой на roll => контент против часовой => upright = поворот на -roll.
    inline Orient makeOrient(cv::Size roi, int roll, int ms = 192) {
        cv::Point2f ctr((roi.width - 1) * 0.5f, (roi.height - 1) * 0.5f);
        cv::Matx23d R = cv::getRotationMatrix2D(ctr, -roll, 1.0);
        double a = roll * CV_PI / 180.0, c = std::abs(std::cos(a)), s = std::abs(std::sin(a));
        double bw = roi.width * c + roi.height * s, bh = roi.width * s + roi.height * c;
        R(0, 2) += bw * 0.5 - roi.width * 0.5; R(1, 2) += bh * 0.5 - roi.height * 0.5;
        double sc = ms / std::max(bw, bh);
        cv::Matx23d S{ sc,0,(ms - bw * sc) * 0.5, 0,sc,(ms - bh * sc) * 0.5 };
        cv::Matx23d F = compose(S, R), I;
        cv::invertAffineTransform(F, I);
        return { cv::Matx23f(F), cv::Matx23f(I) };
    }
}