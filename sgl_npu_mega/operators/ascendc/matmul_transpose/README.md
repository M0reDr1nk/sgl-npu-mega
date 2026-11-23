# WeightQuantA8W4GroupedMxMatmul Example Readme 
# MegaKernel 

算子计算 M * B * K 矩阵与 B * K * N 得到 M * B * N结果

等价： M * B * K-> transpose（1,0,2) -> B * M * K @ 右矩阵(B * K * N) -> B * M * N -> transpose（1,0,2) -> M * B * N

**编译指定用例：**
```bash
bash build.sh
```
**生成测试样例**（在 `data` 下生成 `input/` 与 `golden/`）：

```bash
python3 gen_data.py 2 256 256 256
```

**gen_data.py脚本参数说明：**
| 参数 | 含义 |
| :--- | :--- |
| `batch_size` | 每个专家对应的分组大小 |
| `m` | 矩阵乘的 m 维 |
| `k` | 矩阵乘的 k 维 |
| `n` | 矩阵乘的 n 维 |

需要注意的是，脚本可以生成任意大小n、k数据。


**执行测试样例：**
因采用相对路径，需cd到exe所在位置再执行
```bash
cd build/examples/operators
./matmul_transpose_exe
```

执行结果如下，说明精度比对成功：
```text
Compare success.
```
