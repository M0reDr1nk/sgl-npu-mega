#ifndef MEGAKERNEL_FP8_TYPE_H
#define MEGAKERNEL_FP8_TYPE_H

#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstring>

// 定义 FP8 E4M3 结构体
struct fp8_e4m3 {
    uint8_t data; // 核心：占用 1 字节的底层数据

    // 1. 默认构造函数
    fp8_e4m3() : data(0) {}

    // 2. 直接从底层 uint8_t 净数据构造的显式构造函数（常用于硬件读写）
    explicit fp8_e4m3(uint8_t raw_data) : data(raw_data) {}

    // 3. 核心：支持从 float 隐式转换（构造函数）
    fp8_e4m3(float f) {
        data = float_to_bits_e4m3(f);
    }

    // 4. 赋值运算符重载，允许直接赋值：val = 2.5f;
    fp8_e4m3& operator=(float f) {
        data = float_to_bits_e4m3(f);
        return *this;
    }

    // 5. 类型转换运算符：允许将 fp8_e4m3 隐式或显式转回 float（方便打印和校验）
    operator float() const {
        return bits_e4m3_to_float(data);
    }

private:
    // 辅助函数：将 float 的内存位安全提取为 uint32_t
    static inline uint32_t float_to_bits(float f) {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(float));
        return bits;
    }

    // 核心静态转换函数：Float -> FP8 E4M3 (含饱和处理与就近舍入到偶数)
    static uint8_t float_to_bits_e4m3(float f) {
        uint32_t f_bits = float_to_bits(f);

        uint8_t sign = (f_bits >> 31) & 0x01;
        int32_t exp = ((f_bits >> 23) & 0xFF) - 127; // 提取实际指数
        uint32_t mant = f_bits & 0x7FFFFF;           // 提取23位尾数

        if (std::isnan(f)) return 0x7F;             // 标准 NaN 映射
        if (std::isinf(f)) return (sign << 7) | 0x7E; // 无穷大截断到最大值 240
        if (f == 0.0f)     return sign << 7;

        int32_t target_exp = exp + 7; // E4M3 的 Bias 是 7
        uint8_t res_exp = 0;
        uint32_t res_mant = 0;
        uint32_t shift = 0;

        if (target_exp > 14) {
            // 超出最大表示范围 (240)，执行饱和截断到最大值 (0x7E 即 240)
            return (sign << 7) | 0x7E;
        }
        else if (target_exp > 0) {
            // 规格化数 (Normal)
            res_exp = static_cast<uint8_t>(target_exp);
            res_mant = mant >> 20;
            shift = 20;
        }
        else {
            // 非规格化数 (Subnormal)
            int32_t sub_shift = 1 - target_exp;
            if (sub_shift > 24) return sign << 7; // 太小了直接回归 0

            uint32_t full_mant = mant | 0x800000; // 补回隐含位 1
            res_exp = 0;
            res_mant = full_mant >> (20 + sub_shift);
            shift = 20 + sub_shift;
        }

        // 就近舍入到偶数 (Round to Nearest, Ties to Even)
        uint32_t round_bit = (mant | (target_exp <= 0 ? 0x800000 : 0)) & (1 << (shift - 1));
        uint32_t sticky_mask = (1 << (shift - 1)) - 1;
        uint32_t sticky_bit = (mant | (target_exp <= 0 ? 0x800000 : 0)) & sticky_mask;

        if (round_bit) {
            if (sticky_bit || (res_mant & 1)) {
                res_mant++;
                if (res_mant >= 8) { // 尾数溢出进位
                    res_mant = 0;
                    res_exp++;
                    if (res_exp > 14) return (sign << 7) | 0x7E; // 进位导致指数溢出则饱和
                }
            }
        }

        return (sign << 7) | (res_exp << 3) | (res_mant & 0x07);
    }

    // 反向转换函数：FP8 E4M3 -> Float (用于验证结果)
    static float bits_e4m3_to_float(uint8_t val) {
        uint32_t sign = (val >> 7) & 0x01;
        uint32_t exp = (val >> 3) & 0x0F;
        uint32_t mant = val & 0x07;

        if (exp == 15 && mant == 7) return NAN; // 1111 111 为 NaN

        uint32_t f_bits = sign << 31;
        if (exp == 0 && mant == 0) {
            f_bits |= 0;
        } else if (exp > 0) {
            // 规格化还原
            uint32_t f_exp = exp - 7 + 127;
            uint32_t f_mant = mant << 20;
            f_bits |= (f_exp << 23) | f_mant;
        } else {
            // 非规格化还原
            int32_t leading_zeros = 0;
            while ((mant & 0x08) == 0) {
                mant <<= 1;
                leading_zeros++;
            }
            mant &= 0x07; // 移除隐含位
            uint32_t f_exp = 1 - 7 - leading_zeros + 127;
            uint32_t f_mant = mant << 20;
            f_bits |= (f_exp << 23) | f_mant;
        }

        float f;
        std::memcpy(&f, &f_bits, sizeof(float));
        return f;
    }
};

// 定义 FP8 E8M0 结构体
struct fp8_e8m0 {
    uint8_t data; // 底层仅占用 1 字节

    // 默认构造函数
    fp8_e8m0() : data(0) {}

    // 显式底层数据构造
    explicit fp8_e8m0(uint8_t raw_data) : data(raw_data) {}

    // 核心：支持从 float 隐式转换
    fp8_e8m0(float f) {
        data = float_to_bits_e8m0(f);
    }

    // 赋值运算符重载
    fp8_e8m0& operator=(float f) {
        data = float_to_bits_e8m0(f);
        return *this;
    }

    // 类型转换运算符：隐式/显式转回 float
    operator float() const {
        return bits_e8m0_to_float(data);
    }

private:
    // 辅助函数：安全提取 float 的位
    static inline uint32_t float_to_bits(float f) {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(float));
        return bits;
    }

    // 核心：Float -> FP8 E8M0 转换算法（就近舍入到最接近的2的幂）
    static uint8_t float_to_bits_e8m0(float f) {
        // 由于 E8M0 是无符号格式，负数通常取绝对值或直接饱和到 0（这里采用绝对值处理，符合Scale常见做法）
        if (f < 0.0f) f = -f;

        if (std::isnan(f)) return 0xFF; // 特殊值映射（全1通常保留为NaN/非法的最大指数）
        if (std::isinf(f) || f >= 3.402823e+38f) return 0xFE; // 饱和截断到最大可表示指数
        if (f == 0.0f) return 0x00;     // 0 映射为全 0 (2^-127 极小值，等效于0)

        uint32_t f_bits = float_to_bits(f);
        uint32_t f_exp = (f_bits >> 23) & 0xFF; // 提取 float 的 8 位原始指数（含Bias=127）
        uint32_t f_mant = f_bits & 0x7FFFFF;    // 提取 float 的 23 位尾数

        // 核心逻辑：因为 E8M0 没有尾数，需要根据 float 的尾数大小决定“是否向指数进位”
        // float 的尾数如果大于或等于 0.5（二进制中即最高尾数位为 1，或者刚好处于 0.5 且需要舍入到偶数）
        // 那么转换为 2 的幂时，应该向上进位到下一个指数。
        uint32_t round_bit = f_mant & 0x400000; // 尾数最高位（权重为 0.5）
        uint32_t sticky_bits = f_mant & 0x3FFFFF;

        uint32_t res_exp = f_exp;

        if (round_bit) {
            // 就近舍入到偶数逻辑：如果大于 0.5，或者刚好等于 0.5 且当前指数是奇数（最低位为1）则进位
            if (sticky_bits || (res_exp & 1)) {
                res_exp++;
                if (res_exp > 254) {
                    return 0xFE; // 指数溢出，饱和截断到 254
                }
            }
        }

        return static_cast<uint8_t>(res_exp);
    }

    // 反向还原：FP8 E8M0 -> Float
    static float bits_e8m0_to_float(uint8_t val) {
        if (val == 0xFF) return NAN;
        if (val == 0x00) return 0.0f; // 极小值直接回归 0

        // 构造一个尾数为 0、符号为 0、指数为 val 的标准 float
        uint32_t f_bits = (static_cast<uint32_t>(val) << 23);
        float f;
        std::memcpy(&f, &f_bits, sizeof(float));
        return f;
    }
};

#endif // MEGAKERNEL_FP8_TYPE_H
