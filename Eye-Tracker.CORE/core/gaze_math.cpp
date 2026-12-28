#include "core/gaze_math.h"
#include <opencv2/calib3d.hpp>
#include <algorithm>

namespace gaze {
static cv::Point2f ring(const Landmarks& l,int a,int b){
  cv::Point2f s(0,0); for(int i=a;i<=b;i++) s+=l.pts[i]; return s*(1.f/(b-a+1));
}
static float earOf(const Landmarks& l, const int i[6]){
  return (float)((cv::norm(l.pts[i[1]]-l.pts[i[2]])+cv::norm(l.pts[i[4]]-l.pts[i[5]]))
        /(2.0*cv::norm(l.pts[i[0]]-l.pts[i[3]])+1e-6));
}
Features extract(const Landmarks& lm){
  Features f; f.iris=lm.iris;
  f.nose=lm.pts[1]; f.chin=lm.pts[152]; f.mouthL=lm.pts[61]; f.mouthR=lm.pts[291];
  if(lm.iris){
    f.irisL=ring(lm,468,472); f.irisR=ring(lm,473,477);
    f.eyeLo=lm.pts[33]; f.eyeLi=lm.pts[133]; f.eyeRi=lm.pts[362]; f.eyeRo=lm.pts[263];
    float wL=(float)cv::norm(f.eyeLo-f.eyeLi), wR=(float)cv::norm(f.eyeRi-f.eyeRo);
    f.eyeWidth=std::max((wL+wR)*0.5f,1.f);
    cv::Point2f cL=(f.eyeLo+f.eyeLi)*0.5f, cR=(f.eyeRi+f.eyeRo)*0.5f;
    f.f=((f.irisL-cL)/std::max(wL,1.f)+(f.irisR-cR)/std::max(wR,1.f))*0.5f;
    f.ipd=(float)cv::norm(f.irisL-f.irisR);
    const int A[6]={33,160,158,133,153,144}, B[6]={362,385,387,263,373,380};
    f.ear=(earOf(lm,A)+earOf(lm,B))*0.5f;
    f.faceCenter=(f.irisL+f.irisR)*0.5f;
  } else {
    cv::Point2f re=lm.pts[468], le=lm.pts[473];
    f.eyeWidth=std::max((float)cv::norm(re-le),1.f); f.ipd=f.eyeWidth;
    f.f=(f.nose-(re+le)*0.5f)/f.eyeWidth;
    f.faceCenter=(re+le)*0.5f; f.ear=1;
  }
  return f;
}
static const std::vector<cv::Point3f> kObj={
  {0,0,0},{0,-63.6f,-12.5f},{-43.3f,32.7f,-26},{43.3f,32.7f,-26},
  {-28.9f,-28.9f,-24.1f},{28.9f,-28.9f,-24.1f}
};
bool solvePose(const Features& f, const CameraCfg& cam, Pose& io){
  if(!f.iris){ io.valid=false; return false; }
  std::vector<cv::Point2f> img={f.nose,f.chin,f.eyeLo,f.eyeRo,f.mouthL,f.mouthR};
  if(!io.valid) io.R=cv::Matx33d::eye();
  cv::Vec3d rvec, tvec=io.t;
  cv::Rodrigues(cv::Mat(io.R),rvec);
  bool ok=false;
  try{ ok=cv::solvePnP(kObj,img,cam.K,cam.dist,rvec,tvec,io.valid,cv::SOLVEPNP_ITERATIVE); }
  catch(const cv::Exception&){ ok=false; }
  if(!ok||tvec[2]<200||tvec[2]>1200){ io.valid=false; return false; }
  cv::Mat Rm; cv::Rodrigues(rvec,Rm);
  for(int r=0;r<3;r++) for(int c=0;c<3;c++) io.R(r,c)=Rm.at<double>(r,c);
  io.t=tvec; io.valid=true; return true;
}
cv::Point2f projectStatic(const Features& f, float k, const Config& c){
  cv::Point2f fp=c.calib.fAnchor+(f.f-c.calib.fAnchor)*k;
  return applyH(c.calib.Hs,fp);
}
bool projectComp(const Features& f, const Pose& p, const Config& c, cv::Point2f& out, bool residual){
  if(!p.valid||!f.iris) return false;
  Mount m=mountFor(c.cam.placement,c.screen,c.dpi);
  cv::Size2d mm=screenMM(c.screen,c.dpi);
  const cv::Vec3d eT(0,32.7,-26);
  const double kx=5.0, ky=5.0;
  cv::Vec3d eC=p.R*eT+p.t;
  cv::Vec3d dT(f.f.x*kx, -f.f.y*ky, 1.0); dT/=cv::norm(dT);
  cv::Vec3d dM=m.R*p.R*dT;
  cv::Vec3d EM=m.R*eC+m.t;
  if(dM[2]>-1e-6) return false;
  double s=-EM[2]/dM[2];
  cv::Vec3d P=EM+dM*s;
  cv::Point2f raw((float)((P[0]/mm.width+0.5)*c.screen.width),
                  (float)((0.5-P[1]/mm.height)*c.screen.height));
  out = residual ? applyH(c.calib.Hr,raw) : raw;
  return true;
}
cv::Point2f fallbackProj(const Features& f, float k, const Config& c){
  cv::Point2f df=(f.faceCenter-c.calib.refFace)/std::max(f.eyeWidth,1.f);
  cv::Point2f fp=f.f-df;
  fp=c.calib.fAnchor+(fp-c.calib.fAnchor)*k;
  return applyH(c.calib.Hs,fp);
}
float depthK(float ipd, cv::Point2f last, const Config& c){
  if(!c.depthComp||ipd<1||!c.calib.present) return 1.f;
  const float n[3]={0.05f,0.5f,0.95f};
  float nx=last.x/c.screen.width, ny=last.y/c.screen.height;
  auto seg=[&](float v){
    if(v<=n[1]) return std::make_pair(0,std::clamp((v-n[0])/(n[1]-n[0]),0.f,1.f));
    return std::make_pair(1,std::clamp((v-n[1])/(n[2]-n[1]),0.f,1.f));
  };
  auto sx=seg(nx), sy=seg(ny);
  auto at=[&](int x,int y){ return (float)c.calib.ipdMap[y*3+x]; };
  float ref=(at(sx.first,sy.first)*(1-sx.second)+at(sx.first+1,sy.first)*sx.second)*(1-sy.second)
           +(at(sx.first,sy.first+1)*(1-sx.second)+at(sx.first+1,sy.first+1)*sx.second)*sy.second;
  if(ref<1) return 1.f;
  return std::clamp(ref/ipd,0.6f,1.6f);
}
}