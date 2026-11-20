# MXFP8BatchMatmulTla Example Readme


## 使用示例
- 当前布局固定为 A `RowMajor`、B `Weight4BitnZ`、C `RowMajor`。B 的逻辑矩阵仍对应
  `trans_b=1`，但物理存储按 `[K/32, N/16, 16, 32]` 分形排布后进行 FP4 打包。

- 仅支持 Ascend 950（编译时设置 `-DCATLASS_ARCH=3510`）。
- `batch`、`m`、`n`、`k` 必须为正数。
- `k` 必须为偶数。B 数据会分别将 K、N 补齐到 32、16 的整数倍后转换为 `Weight4BitnZ`；
  推荐使用与 tile 对齐的尺寸（例如 128 的整数倍）。
- 数据生成脚本目前仅支持 `trans_a=0`、`trans_b=1`。

```bash
# 编译
bash build.sh -p A5
# 生成测试样例（在 sgl_npu_mega/operators/ascendc/matmulA5_w4a8/data 下生成 bin）
cd sgl_npu_mega/operators/ascendc/matmulA5_w4a8
python3 gen_data.py 5 5 256 256 256 0 1
# 输入参数分别对应 b, m, n, k, trans_a, trans_b
# trans_a表示A矩阵是否转置，0是不转置，1是转置
# trans_b表示B矩阵是否转置，0是不转置，1是转置

# 执行测试样例 注意需要cd到路径下执行，因读取相对路径数据。
cd build/examples/operators
./matmulA5_w4a8_exe
```

执行结果如下，说明精度比对成功。

```
Compare success.
```