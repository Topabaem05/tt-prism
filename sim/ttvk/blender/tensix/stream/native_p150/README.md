# Blender 5.3.1 / Blackhole P150 실험

[실측과 이미지](../../../../../../artifacts/research/blender-53/tensix/stream/native_p150/README.md) · [네이티브 패치](blender-5.3.1-p150.patch)

## 두 가지 실행 경로

* Blender 빌드에 적용하는 패치는 DeviceType, 장치 마스크, Preferences, CLI, 장치 생성, 장면 내보내기와 Cycles의 타일별 render_samples를 연결한다. P150Device가 CPUDevice의 호스트 메모리, 동기화와 필름 처리를 재사용한다. P150의 샘플 처리 분기는 C++에서 별도 TTNN 프로세스를 실행한다. 호출 실패 시 장치 오류를 반환한다. CPU 경로 추적 루프로 넘어가지 않는다. Blender의 타일 시작 번호, 샘플 수와 오프셋을 전달하고 RGB, class A 합계와 샘플 수를 필름에 반영한다. 이미 수렴한 픽셀도 타일 실행 시 계산한 뒤 필름 반영을 건너뛴다.
* 실측 도구 run.sh와 full.py는 같은 C++ 브리지에 전체 픽셀과 샘플 범위를 한 번에 넘긴다. 이때 각 픽셀의 수렴은 BRISC가 판단한다. 기본 Cycles와 동일한 이웃 픽셀 확장 필터, 렌즈 필터, OIDN, 컴포지터를 실행하지 않는다. 호스트에서 장면 평가, BVH 작성, 커널 제출과 저장을 수행한다. 이 경로의 시간은 네이티브 Blender 전체 실행 시간이 아니다.

## Linux 설치본으로 테스트하기

하드웨어 시험용 패키지는 `.cache/tensix/native_p150/blender-5.3.1-p150-linux-x64.tar.gz`에 있다. Linux x86-64의 TTNN 0.85.0 및 torch가 설치된 환경에서 압축을 푼다. macOS 및 공식 Blender 설치본은 변경하지 않는다. 패치한 헤드리스 빌드는 환경 설정의 장치 열거와 CLI를 지원한다. 데스크톱 환경 설정 창과 대화식 뷰포트는 검증하지 않았다.

```bash
tar xzf blender-5.3.1-p150-linux-x64.tar.gz
export TTDX_PYTHON="$(command -v python3)"
install/blender-p150 --factory-startup -b --disable-autoexec --python-exit-code 9 -P install/p150/native_smoke.py -- --cycles-device P150
install/blender-p150 --factory-startup -b --disable-autoexec --python-exit-code 9 -P install/p150/test_group.py -- --cycles-device P150
TTDX_SPLASH_PROXY="$PWD/install/p150/demo.npz" install/blender-p150 --factory-startup -b --disable-autoexec blender-5.3-splash.blend --python-exit-code 9 -P install/p150/native_demo.py -- --cycles-device P150
```

세 명령은 현재 디렉터리에 각각 native.png, group.png, demo-native.png를 만든다. 마지막 명령은 원본 파일 경로를 지정해야 한다. 원본 프레임에서 샘플 설정을 읽고 128 × 72로 렌더한다. TTDX_WIDTH와 TTDX_HEIGHT를 설정하면 해상도가 바뀐다. 디노이즈, 보더, 투명 필름, 컴포지팅, 시퀀서와 별도 패스는 끈다. Grease Pencil 6개는 EGL 컨텍스트를 요구해 메모리에서만 제거한다. 저장한 원본 파일은 변경하지 않는다. 이 명령은 검증한 프레임의 단순화 장면을 명시적으로 선택한다. 4K 실측에는 아래의 full.py를 사용했다.

일반 장면에서는 TTDX_SPLASH_PROXY를 설정하지 않는다. 렌더 엔진은 Cycles로 지정한다. 활성 출력, 그룹 인스턴스별 입력과 출력, 리라우트, RGB와 Value, 일부 상수 Math 및 완전히 선택된 Mix Shader 경로를 따라간다. 기본 UV의 이미지와 상수 색을 받는 Mix Color 한 단계에 MIX, ADD, SUBTRACT와 두 번째 색이 상수인 MULTIPLY를 지원한다. 이때 두 입력의 RGB를 6 × 3 행렬로 변환하고 벡터 클램프한 뒤 RGB8 텍스처에 담는다. 64 × 64 분해능, 클리핑, 필터링 순서에 따라 Cycles와 오차가 난다. 이 연산은 그룹 검증 장면에서 사용한다. 고정 스플래시 패킷은 사전에 준비한 텍스처를 사용한다.

## 재현

tt-hyrender 루트에서 실행한다. Blender 배포본의 cycles/source 아래에 있는 헤더가 필요하다. 다른 설치 위치는 CYCLES_SOURCE로 지정한다. 고정 데모의 입력과 팔레트는 extract.py와 demo.py로 생성한다. 설치본과 원격 실측용 압축 파일은 로컬 캐시에만 보관한다. 원본 데모의 SHA-256과 프레임, 재질 대응표는 실측 폴더에 보관한다.

```bash
N=sim/ttvk/blender/tensix/stream/native_p150
F=.cache/tensix/native_p150
O=artifacts/research/blender-53/tensix/stream/native_p150
SC="$HOME/Downloads/blender-5.3-splash.blend"
BL="$HOME/Library/Application Support/Steam/steamapps/common/Blender/Blender.app/Contents/MacOS/Blender"
mkdir -p "$F" "$O"
"$BL" --factory-startup -b -noaudio --disable-autoexec "$SC" --python-exit-code 5 -P "$N/reference.py" -- --cycles-device METAL --cycles-print-stats
"$BL" --factory-startup -b -noaudio --disable-autoexec "$SC" --python-exit-code 5 -P "$N/extract.py"
python3 "$N/build.py"
python3 "$N/probe.py"
python3 "$N/demo.py"
python3 "$N/frame.py" "$F/demo.npz" "$F/full.npz" 3840 2160
"$BL" -b --factory-startup -noaudio --python-exit-code 5 -P "$N/test_live.py"
"$BL" -b --factory-startup -noaudio --python-exit-code 5 -P "$N/test_group.py"
"$BL" -b --factory-startup -noaudio --python-exit-code 5 -P "$N/test_materials.py"
bash "$N/sim.sh"
python3 "$N/adaptive.py"
sed 's/probe.npz smoke.npy/adaptive.npz adaptive.npy/' "$N/sim.sh" | bash
"$BL" --factory-startup -b -noaudio --disable-autoexec --python-exit-code 5 -P "$N/control.py" -- --cycles-device METAL
TTDX_TIMING=1 "$BL" --factory-startup -b -noaudio --disable-autoexec --python-exit-code 5 -P "$N/control.py" -- --cycles-device METAL
TTDX_FULL=1 "$BL" --factory-startup -b -noaudio --disable-autoexec --python-exit-code 5 -P "$N/control.py" -- --cycles-device METAL
```

native.py는 깨끗한 Blender v5.3.1 소스 루트를 인자로 받아 패치를 생성하고 git apply --check를 실행한다. Linux에서 linux.sh 옆에 패치를 두고 별도 빌드 디렉터리에서 실행한다. 시험 환경은 Clang 20과 Ubuntu 22.04였다. EGL 및 charconv 문제는 retry.sh로 보완했다. dist.sh는 원격 시험용 이름 ttdx-build.sh와 ttdx-build5.sh로 각각 저장한 linux.sh와 retry.sh를 함께 묶는다. overlay.py는 동일 버전의 Python 모듈과 재현 스크립트를 설치본에 반영한다. compile.sh와 registry.sh는 전체 빌드와 별도로 Linux 컨테이너의 /work/patched 아래 소스와 /work/headers/usr/include 아래 의존 헤더로 여섯 번역 단위와 장치 열거 검사기를 빌드한다. 빌드한 registry는 실물 장치가 없으면 종료 코드 3을 반환한다. 이를 F 폴더에 놓고 package.sh를 실행하면 검증 패키지를 만든다.

Linux x86-64, TTNN 0.85.0, torch와 P150 한 장을 사용한다. run.sh를 압축 해제한 폴더에서 실행한다. 4K 전체 렌더는 같은 폴더에서 full.py를 실행한다. 완료한 48행마다 커널 및 필름 해시, 실제 샘플 수, 장치 카운터를 남긴다. 다시 실행할 때는 완료된 구간의 해시를 재검증한 뒤 건너뛴다. 동시에 같은 카드를 사용하는 다른 작업을 실행하지 않는다.

```bash
unzip "$F/transfers/ttdx-sobol-results.zip" -d "$F/recovered"
"$BL" --factory-startup -b -noaudio --python-exit-code 5 -P "$N/display.py"
python3 "$N/verify.py"
unzip "$F/transfers/ttdx-4k-results.zip" -d "$F/full-capture"
"$BL" --factory-startup -b -noaudio --python-exit-code 5 -P "$N/finish.py"
python3 "$N/score4k.py"
unzip "$F/transfers/ttdx-native-results.zip" -d "$F/native-capture"
unzip "$F/transfers/ttdx-native-demo.zip" -d "$F/native-demo"
unzip "$F/transfers/ttdx-group.zip" -d "$F/native-group"
python3 "$N/verify_native.py"
```

패치한 Blender는 실행 권한이 있는 dispatch.py의 절대경로를 TTDX_DISPATCH로 전달한다. TTNN이 설치된 Python이 PATH에서 먼저 선택되어야 한다. dispatch.py, worker.py, table.bin과 cycles.cpp는 같은 디렉터리에 둔다. TTDX_PACKET은 Blender가 렌더마다 설정하고 정리한다. 장치 열거 시 단일 Tenstorrent 노드와 실행기 접근을 확인하고 실제 실행 시 Blackhole 아키텍처 및 시뮬레이터 사용 여부를 검사한다. 장치 열거만으로 제품 모델까지 식별하지 않는다.

```bash
export TTDX_DISPATCH="$PWD/experiment/dispatch.py"
chmod +x "$TTDX_DISPATCH"
native/install/blender --factory-startup -b --disable-autoexec --python-exit-code 5 -P native/native_smoke.py -- --cycles-device P150
```

일반 장면은 live.py가 평가된 메시, UV, 한 개의 각도 0인 Sun과 상수 배경, 직접 연결된 지원 재질을 읽는다. 지원 범위를 벗어나는 노드 연결은 오류를 반환한다. 원본 스플래시의 복잡한 셰이더 그룹은 별도의 근사 모드를 사용한다. TTDX_SPLASH_PROXY에 demo.npz 절대 경로를 명시해야 한다. 원본 파일과 프레임 396만 지원한다. 이때 해상도를 지정하고 use_border, film_transparent를 해제한다. 미리 내보낸 장면이므로 저장되지 않은 편집 내용은 반영되지 않는다.

## 구현 범위

- Cycles의 원본 함수와 출처 해시는 kernels.json에 기록한다. 최대 256샘플, 16바운스, 458,752삼각형, 124재질, 8장까지의 64×64 선형 RGB8 이미지로 제한된다. 데모는 최대 200샘플, 시드 0, 256개 패턴 × 256점의 Tabulated Sobol을 사용한다. 카메라와 표면이 2차원 난수를 공유하는 표에서 차원별로 순열을 적용한다. 원본의 모든 난수 차원 배정과 일치하지 않는다.
- surface.hpp는 Lambert와 투명 BSDF, 방출, GGX 반사 및 확산 혼합, 매끄러운 유리의 프레넬 반사, 굴절 및 전반사, 다중 산란 경로를 처리한다. Principled의 일부 입력만 지원하며 볼륨, 코팅, 서브서피스, 이방성, 임의 셰이더 그룹과 원본 헤어 BSDF는 구현하지 않았다. 헤어 곡선은 반경이 변하는 리본으로 변환한다. UV는 고정소수점이며 반복과 쌍선형 보간을 사용한다.
- BVH, 교차, 표면과 적응형 샘플링은 BRISC에서 실행한다. TTNN HiFi4 행렬곱 및 벡터 클램프는 Mix Color와 별도 Display P3 필름 변환에 사용한다. 이 변환은 장치에서 선형 필름을 회수한 뒤 다시 전송한다. 비교용 PNG는 선형 RGB에 Blender 색상 관리를 적용한다.
- 생성된 소스에는 기존 Cycles 저작권 고지와 라이선스를 유지한다. 검증 패키지에는 Apache 2.0과 BSD 3-Clause 전문을 포함한다.

## 보조 검증

회수한 압축 파일은 F 아래 transfers에 있다. 위 압축 해제 명령은 이 폴더를 입력 경로로 지정한다. 검증용 선형 필름, P3 결과와 각 구간의 카운터는 별도로 보관한다. 4K 완료 후 독립 저장한 상단과의 일치 여부, 색 변환 오차와 전송 파일 해시는 다음 순서로 확인한다.

```bash
mkdir -p "$F/upper" "$F/full-capture"
tar xf "$F/transfers/ttdx-upper.tar" -C "$F/upper"
tar xf "$F/transfers/ttdx-aux.tar" -C "$F/full-capture"
"$BL" --factory-startup -b -noaudio --disable-autoexec --python-exit-code 5 -P "$N/partial.py"
python3 "$N/verify_aux.py"
```
