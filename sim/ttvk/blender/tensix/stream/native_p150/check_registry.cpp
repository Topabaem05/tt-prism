// Link this check with the patched upstream Cycles sources (not an emulation).
#include "device/device.h"
#include <iostream>
int main(){
  using namespace ccl;
  if(Device::type_from_string("P150")!=DEVICE_P150 ||
     std::string(Device::string_from_type(DEVICE_P150))!="P150")return 2;
  const auto cards=Device::available_devices(DEVICE_MASK_P150);
  std::cout<<"Cycles P150 registry: "<<cards.size()<<std::endl;
  if(cards.empty())return 3;
  if(cards.size()!=1 || cards.front().type!=DEVICE_P150)return 4;
  std::cout<<cards.front().id<<" "<<cards.front().description<<std::endl;
}
