#include "types.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <chrono>
using json = nlohmann::json;

namespace gaze {
    int64_t nowNs() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static cv::Matx33d mat3(const json& j) {
        cv::Matx33d m;
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) m(r, c) = j.at(r).at(c).get<double>();
        return m;
    }
    static json mat3j(const cv::Matx33d& m) {
        json j = json::array();
        for (int r = 0; r < 3; r++) j.push_back(json::array({ m(r,0),m(r,1),m(r,2) }));
        return j;
    }
    Config Config::load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open config: " + path);
        json j; f >> j;
        Config c;
        if (j.at("version").get<int>() != 1) throw std::runtime_error("version must be 1");
        auto& jc = j.at("cameras").at(0);
        c.cam.device = jc.value("device_index", 0);
        c.cam.res = { jc.at("resolution").at(0).get<int>(), jc.at("resolution").at(1).get<int>() };
        c.cam.fps = jc.value("fps_target", 30);
        c.cam.placement = jc.value("placement_preset", "bottom_center");
        c.cam.roll = jc.value("orientation_roll_deg", 0);
        if (c.cam.roll < 0 || c.cam.roll>315 || c.cam.roll % 45) throw std::runtime_error("roll must be 0..315 step 45");
        if (jc.contains("intrinsic_matrix")) c.cam.K = mat3(jc["intrinsic_matrix"]);
        if (jc.contains("distortion_coeffs")) {
            auto& d = jc["distortion_coeffs"];
            for (int i = 0; i < std::min<int>(5, (int)d.size()); i++) c.cam.dist[i] = d[i].get<double>();
        }
        auto& g = j.at("geometry");
        c.screen = { g.at("screen_dims_px").at(0).get<int>(), g.at("screen_dims_px").at(1).get<int>() };
        c.dpi = g.value("screen_dpi", 96.0);
        c.depthComp = g.value("depth_compensation_enabled", false);
        c.transComp = g.value("translational_compensation_enabled", true);
        auto& t = j.at("tracking_params");
        c.detModel = t.value("detector_model_path", c.detModel);
        c.meshModel = t.value("model_path", "");
        c.confThr = t.value("confidence_threshold", 0.5f);
        c.alpha = t.value("smoothing_alpha", 0.35f);
        if (c.alpha <= 0 || c.alpha > 1) throw std::runtime_error("smoothing_alpha in (0,1]");
        c.pnp = t.value("head_pose_method", "pnp") == "pnp";
        c.fallback = t.value("fallback_enabled", true);
        auto& v = j.at("visual_overlay");
        std::string hex = v.value("color_hex", "#00FF88");
        c.rgba = (std::stoul(hex.substr(1), nullptr, 16) << 8) | 0xFF;
        c.radius = v.value("radius_px", 12.0f); c.opacity = v.value("opacity", 0.9f);
        std::string st = v.value("style", "circle");
        c.style = st == "ring" ? 1 : st == "crosshair" ? 2 : 0;
        if (j.contains("calibration") && !j["calibration"].is_null()) {
            auto& k = j["calibration"];
            c.calib.present = true;
            c.calib.Hs = mat3(k.at("H_static")); c.calib.Hr = mat3(k.at("H_res"));
            for (int i = 0; i < 9; i++) c.calib.ipdMap[i] = k.at("ipd_map").at(i).get<double>();
            c.calib.fAnchor = { k.at("f_anchor").at(0).get<float>(), k.at("f_anchor").at(1).get<float>() };
            c.calib.refFace = { k.at("ref_face").at(0).get<float>(), k.at("ref_face").at(1).get<float>() };
            c.calib.earBase = k.value("ear_base", 0.25f);
        }
        return c;
    }
    void Config::saveCalib(const std::string& path, const Calibration& c) {
        json j; { std::ifstream f(path); f >> j; }
        json k;
        k["H_static"] = mat3j(c.Hs); k["H_res"] = mat3j(c.Hr); k["ipd_map"] = c.ipdMap;
        k["f_anchor"] = { c.fAnchor.x,c.fAnchor.y }; k["ref_face"] = { c.refFace.x,c.refFace.y };
        k["ear_base"] = c.earBase;
        j["calibration"] = k;
        std::string tmp = path + ".tmp";
        { std::ofstream o(tmp); o << j.dump(2); }
        std::remove(path.c_str()); std::rename(tmp.c_str(), path.c_str());
    }
}