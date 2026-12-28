#pragma once
#include "core/types.h"
#include <opencv2/calib3d.hpp>
#include <cmath>

namespace gaze {
struct Mount { cv::Matx33d R; cv::Vec3d t; };   // камера -> монитор (M: X→, Y↑, Z к зрителю)
inline cv::Size2d screenMM(cv::Size px, double dpi){ return {px.width/dpi*25.4, px.height/dpi*25.4}; }
inline cv::Matx33d Rx(double d){ double a=d*CV_PI/180,c=cos(a),s=sin(a); return {1,0,0, 0,c,-s, 0,s,c}; }
inline cv::Matx33d Ry(double d){ double a=d*CV_PI/180,c=cos(a),s=sin(a); return {c,0,s, 0,1,0, -s,0,c}; }
inline Mount mountFor(const std::string& p, cv::Size scr, double dpi){
  cv::Size2d mm=screenMM(scr,dpi);
  double hx=mm.width*0.5, hy=mm.height*0.5, x=0,y=0,pitch=0,yaw=0;
  bool top=p.rfind("top",0)==0, bot=p.rfind("bottom",0)==0;
  bool left=p.find("left")!=std::string::npos, right=p.find("right")!=std::string::npos;
  if(top){ y=hy+20; pitch=15; } else if(bot){ y=-hy-20; pitch=-15; }
  if(left){ x=-hx-20; yaw=15; } else if(right){ x=hx+20; yaw=-15; }
  cv::Matx33d Rz180{-1,0,0, 0,-1,0, 0,0,1};
  return { Ry(yaw)*Rx(pitch)*Rz180, cv::Vec3d(x,y,25) };
}
inline cv::Point2f applyH(const cv::Matx33d& H, cv::Point2f p){
  double w=H(2,0)*p.x+H(2,1)*p.y+H(2,2);
  if(std::abs(w)<1e-9) w=1e-9;
  return {(float)((H(0,0)*p.x+H(0,1)*p.y+H(0,2))/w), (float)((H(1,0)*p.x+H(1,1)*p.y+H(1,2))/w)};
}
inline cv::Point2f undist(cv::Point2f p, const CameraCfg& c){
  std::vector<cv::Point2f> in{p}, out;
  cv::undistortPoints(in,out,c.K,c.dist,cv::noArray(),c.K);
  return out[0];
}
}