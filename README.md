# AIParsing
This respository includes a PyTorch implementation of the TIP2022 paper AIParsing:Anchor-Free Instance-Level Human Parsing. 

## Requirements:<br>
python 3.7<br>
PyTorch 1.7.1<br>
cuda 10.1 <br>

The detail environment can be find in AIParsing_env.yaml.

## Compiling<br>

Apex install:

git clone https://github.com/NVIDIA/apex <br>
cd apex <br>
pip install -v --disable-pip-version-check --no-cache-dir --global-option="--cpp_ext" --global-option="--cuda_ext" ./ <br>
or python setup.py build develop <br>

cd models<br>
sh make.sh<br>

cd ..<br>
LDSHARED="g++ -shared -static-libstdc++" python setup.py build develop<br>


## Dataset and pretrained model<br>
Plesae download [CIHP](https://drive.google.com/open?id=1OLBd23ufm6CU8CZmLEYMdF-x2b8mRgxV) dataset<br>

[Well-trained models on the CIHP and LV-MHP datasets](https://tjueducn-my.sharepoint.com/:f:/g/personal/zhangsanyi_tju_edu_cn/EhLaPw8f2nBAsosG1FaOZ4MBkmcQkTy61SrvbOZ7jR9xHA?e=wbbmgq) (MM:aiparsing)<br>


## Evaluation<br>
bash test_CIHP_R50_75epoch.sh<br>

## Training<br>
bash train_CIHP_R50_75epoch.sh<br>

The launchers require the pinned Python 3.7/PyTorch 1.7.1 environment. The
current shell must not be the default `base` environment:

```bash
conda env create -f AIParsing_env.yaml
conda activate segformerhuman
```

On Windows, the original environment file contains Linux-specific build
records. Use the Windows-compatible variant instead:

```powershell
conda env create -f AIParsing_env_windows.yaml
conda activate segformerhuman
```

The Windows file installs the legacy PyTorch CUDA wheels through pip because
the old Conda PyTorch DLL package can fail to load on current Windows
versions.

If the environment already exists, use `conda activate segformerhuman` before
running the commands above. If creation stopped while building `mmcv-full` or
`pycocotools`, those packages were the failure: AIParsing does not use mmcv,
and the environment file now installs pycocotools from conda instead of
compiling an obsolete pip source archive. Repair the existing environment with:

```bash
conda install -n segformerhuman -c conda-forge pycocotools=2.0.2
conda activate segformerhuman
```

The launchers now stop with an actionable message instead of cascading shell
errors when the environment is wrong.

## Reproducing InclusiveHuman-10k grouped mIoU

The InclusiveHuman-10k release is not bundled. Convert or arrange it in the
same COCO-style layout used by AIParsing:

```
InclusiveHuman-10k/
  train_img/  val_img/  test_img/
  train_parsing/  val_parsing/  test_parsing/
  train_seg/  val_seg/  test_seg/
  annotations/InclusiveHuman10k_{train,val,test}.json
```

Each annotation must contain `images`, `annotations`, and `categories`; each
instance annotation must have a `parsing` filename. AIParsing parsing labels
must be zero-based and correspond to the sorted category order. Set the root
before running (the Windows equivalent is `$env:AIPARSING_INCLUSIVE_ROOT =
...`):

The downloaded InclusiveHuman-10k release is semantic COCO data, so convert
it before training. Run this from the activated `segformerhuman` environment:

```powershell
python tools\convert_inclusivehuman10k.py `
  --source-root "C:\Projects\AIParsing\InclusiveHuman-10K" `
  --output-root "C:\Projects\AIParsing\InclusiveHuman-10K-aiparsing"
$env:AIPARSING_INCLUSIVE_ROOT = `
  "C:\Projects\AIParsing\InclusiveHuman-10K-aiparsing"
```

The converter creates one person instance per image, writes zero-based parsing
PNG masks, and preserves the 62-category taxonomy as parsing channels.

```bash
export AIPARSING_INCLUSIVE_ROOT=/data/InclusiveHuman-10k
bash train_InclusiveHuman10k_R101_75epoch.sh \
  AIParsing.NUM_PARSING <number-of-categories>
bash test_InclusiveHuman10k_R101_75epoch.sh \
  MODEL.WEIGHT checkpoints/InclusiveHuman10k_R101_75epoch/model_final.pth
```

After inference, compare the generated `parsing_predict` PNGs with the
dataset's semantic validation masks. Pass the exact category names from the
InclusiveHuman-10k annotation (do not infer them from the example):

```bash
python tools/evaluate_grouped_miou.py \
  --predictions checkpoints/InclusiveHuman10k_R101_75epoch/test/parsing_predict \
  --ground-truth /data/InclusiveHuman-10k/val_seg \
  --annotation-file /data/InclusiveHuman-10k/annotations/InclusiveHuman10k_val.json \
  --common-classes <common-class-1> <common-class-2> \
  --disability-classes <disability-class-1> <disability-class-2>
```

The evaluator uses one accumulated pixel confusion matrix and prints
`overall_miou`, `disability_miou`, and `common_miou`. Use
`--exclude-classes background` if the published metric excludes background.

### AMD ROCm

The legacy environment is CUDA-only. For an AMD GPU, install the host ROCm
driver/runtime first, then create the modern environment:

```bash
bash tools/setup_rocm.sh
conda activate aiparsing-rocm
bash make.sh
LDSHARED="g++ -shared -static-libstdc++" python setup.py build_ext --inplace
```

The ROCm environment removes the old Apex dependency and uses device-aware
PyTorch tensor creation. The custom `.cu` extensions still require a ROCm
build check: current PyTorch no longer ships the legacy THC headers used by
AIParsing's deformable convolution, deformable pooling, and focal-loss
kernels. Until those kernels are migrated to current ATen/HIP APIs, the
ROCm environment is a porting baseline, not a claim of full training
compatibility.

On Ubuntu, the HIP build also needs the system hipBLASLt headers:

```bash
sudo apt update
sudo apt install libhipblaslt-dev ninja-build
```

## Acknowledgment  
This project is created based on the [Parsing R-CNN](https://github.com/soeaver/Parsing-R-CNN), [CenterMask](https://github.com/youngwanLEE/CenterMask)

If this code is helpful for your research, please cite the following paper:

<p>
@article{AIParsing2022,<br>
&emsp;  title={AIParsing: Anchor-Free Instance-Level Human Parsing},<br>
&emsp;   author={Sanyi Zhang, Xiaochun Cao, Guo-jun Qi, Zhanjie Song, Jie Zhou},<br>
&emsp;       journal={IEEE Transactions on Image Processing (TIP)},<br>
&emsp;       year={2022},<br>
&emsp;       volume={31},<br>
&emsp;       pages={5599-5612}<br> 
}
  </p>
