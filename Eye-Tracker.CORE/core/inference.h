#pragma once
#include "core/types.h"
#include <opencv2/dnn.hpp>
#include <opencv2/objdetect.hpp>

namespace gaze {
	class Inference {
		cv::Ptr<cv::FaceDetectorYN> det;
		cv::dnn::Net mesh;
		bool hasMesh = false;
		cv::Mat input, blob, small, rgb, rgb32;
		cv::Point2f roiC{ 0,0 }; float roiS = 0;
		int sinceDetect = 999;
		bool meshPass(const cv::Mat& frame, int roll, Landmarks& out);
	public:
		bool init(const Config& c);
		bool run(const cv::Mat& frame, int roll, Landmarks& out);
		bool iris() const { return hasMesh; }
		void reset() { roiS = 0; sinceDetect = 999; }
	};
}