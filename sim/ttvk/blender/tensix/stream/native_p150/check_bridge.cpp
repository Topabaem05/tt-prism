#include "bridge.h"
#include <iostream>
int main(int argc,char **argv){
  if(argc!=3 && argc!=9)return 2;
  std::vector<int> tile;
  if(argc==9)for(int i=1;i<argc;i++)tile.push_back(std::stoi(argv[i]));
  std::vector<ttdx::Pixel> film(std::stoi(argv[argc==3?1:5])*std::stoi(argv[argc==3?2:6]));
  if(!ttdx::render(film,tile))return 1;
  std::cout<<"C++ bridge verified "<<film.size()<<" pixels\n";
}
