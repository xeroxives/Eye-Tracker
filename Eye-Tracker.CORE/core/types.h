#pragma once
#include "gaze_shm.h"
#include <opencv2/core.hpp>
#include <array>
#include <string>
#include <vector>
#include <cstdint>
#include <cstdio>

#define GLOG(...) do{ std::fprintf(stderr,"[gaze] " __VA_ARGS__); std::fprintf(stderr,"\n"); }while(0)

namespace gaze {
	int64_t nowNs();

	struct Landmarks {
		std::array<cv::Point2f, 478> pts{};
		bool face = false, iris = false; float conf = 0; cv::Rect2f box;
	};
	struct Features {
		cv::Point2f f{}, faceCenter{}, irisL{}, irisR{}, nose{}, chin{};
		cv::Point2f eyeLo{}, eyeLi{}, eyeRi{}, eyeRo{}, mouthL{}, mouthR{};
		float eyeWidth = 1, ipd = 0, ear = 1; bool iris = false;
	};
	struct Pose { cv::Matx33d R = cv::Matx33d::eye(); cv::Vec3d t{ 0,0,600 }; bool valid = false; };
	struct Sample {
		bool valid = false; float x = 0, y = 0, conf = 0, fps = 0, latency = 0, ipd = 0;
		uint32_t status = HP_OK, flags = 0; int64_t ts = 0; uint64_t frame = 0;
	};
	struct CameraCfg {
		int device = 0; cv::Size res{ 1280,720 }; int fps = 30, roll = 0;
		std::string placement = "bottom_center";
		cv::Matx33d K{ 900,0,640, 0,900,360, 0,0,1 };
		cv::Vec<double, 5> dist{ 0,0,0,0,0 };
	};
	struct Calibration {
		bool present = false;
		cv::Matx33d Hs = cv::Matx33d::eye(), Hr = cv::Matx33d::eye();
		std::array<double, 9> ipdMap{};
		cv::Point2f fAnchor{}, refFace{};
		float earBase = 0.25f;
	};
	struct Config {
		cv::Size screen{ 1920,1080 }; double dpi = 96;
		bool depthComp = false, transComp = true, pnp = true, fallback = true;
		float confThr = 0.5f, alpha = 0.35f;
		std::string detModel = "models/face_detection_yunet.onnx";
		std::string meshModel = "models/face_mesh_iris.onnx";
		uint32_t rgba = 0x00FF88FF; float radius = 12, opacity = 0.9f; int style = 0;
		CameraCfg cam; Calibration calib;
		static Config load(const std::string& p);
		static void saveCalib(const std::string& p, const Calibration& c);
	};
}