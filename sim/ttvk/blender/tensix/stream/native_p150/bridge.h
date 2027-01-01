// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#ifdef __linux__
#  include <spawn.h>
#  include <dirent.h>
#  include <cstring>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace ttdx {
struct Pixel {float rgb[3], alpha, aux[4];};
static_assert(sizeof(Pixel)==32);
inline bool ready(){
#ifdef __linux__
  const char *exe=std::getenv("TTDX_DISPATCH");
  if(!exe || exe[0]!='/' || access(exe,X_OK)!=0)return false;
  DIR *dir=opendir("/dev/tenstorrent");
  if(!dir)return false;
  int n=0;
  while(auto *e=readdir(dir)){
    std::string name(e->d_name);
    if(name.find_first_not_of("0123456789")==std::string::npos &&
       access(("/dev/tenstorrent/"+name).c_str(),R_OK|W_OK)==0)++n;
  }
  closedir(dir);
  return n==1;
#else
  return false;
#endif
}
inline bool render(std::vector<Pixel>& film, const std::vector<int>& tile){
#ifdef __linux__
  if(!ready() || film.empty() || (!tile.empty() && tile.size()!=8))return false;
  char path[]="/tmp/cycles-ttdx-XXXXXX";
  int fd=mkstemp(path);
  if(fd<0)return false;
  close(fd);
  struct Temp { const char *file; ~Temp(){unlink(file);} } temp{path};
  std::vector<std::string> args={std::getenv("TTDX_DISPATCH"),path};
  for(int i:tile)args.push_back(std::to_string(i));
  std::vector<char*> argv;
  for(auto &a:args)argv.push_back(a.data());
  argv.push_back(nullptr);
  pid_t pid;
  if(posix_spawn(&pid,argv[0],nullptr,nullptr,argv.data(),environ)!=0)return false;
  int status=0;
  while(waitpid(pid,&status,0)<0)if(errno!=EINTR)return false;
  if(!WIFEXITED(status)||WEXITSTATUS(status)!=0)return false;
  std::ifstream in(path,std::ios::binary);
  if(!in.read(reinterpret_cast<char*>(film.data()),film.size()*sizeof(Pixel)) ||
     in.peek()!=std::char_traits<char>::eof())return false;
  for(const auto &p:film){
    if(p.alpha!=1)return false;
    for(float v:p.rgb)if(!std::isfinite(v))return false;
    for(float v:p.aux)if(!std::isfinite(v))return false;
  }
  return true;
#else
  (void)film;(void)tile;return false;
#endif
}
}
