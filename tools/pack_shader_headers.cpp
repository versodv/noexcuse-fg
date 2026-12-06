// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static bool readFile(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    out.resize((size_t)sz);
    size_t got = fread(out.data(), 1, (size_t)sz, f);
    fclose(f);
    return got == (size_t)sz;
}

static void writeByteArray(FILE* fo, const char* symName, const std::vector<uint8_t>& b) {
    fprintf(fo, "static const uint8_t %s[%zu] = {\n", symName, b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        if (i % 16 == 0) fprintf(fo, "  ");
        fprintf(fo, "0x%02X%s", b[i], (i + 1 < b.size()) ? "," : "");
        if (i % 16 == 15 || i + 1 == b.size()) fprintf(fo, "\n");
    }
    fprintf(fo, "};\n");
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage:\n");
        fprintf(stderr, "  %s island <island_dxbc_dir> <out_island_shaders_4k.h>\n", argv[0]);
        fprintf(stderr, "  %s r3opt  <r3opt_dxbc_dir>  <out_rdna3_opt_shaders.h>\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string inDir = argv[2];
    std::string outPath = argv[3];
    if (!inDir.empty() && inDir.back() != '\\' && inDir.back() != '/') inDir.push_back('/');

    FILE* fo = fopen(outPath.c_str(), "wb");
    if (!fo) {
        fprintf(stderr, "Failed to open output header: %s\n", outPath.c_str());
        return 1;
    }
    fprintf(fo, "#pragma once\n#include <cstdint>\n#include <cstddef>\n\n");

    if (mode == "island") {
        size_t total = 0;
        for (int pn = 156; pn <= 186; ++pn) {
            std::string p = inDir + "mlfi_4k_pass" + std::to_string(pn) + "_fp16.dxbc";
            std::vector<uint8_t> b;
            if (!readFile(p, b)) {
                fprintf(stderr, "Missing island shader: %s\n", p.c_str());
                fclose(fo);
                return 1;
            }
            total += b.size();
            char sym[64];
            snprintf(sym, sizeof(sym), "k_mlfi_4k_pass%d_fp16", pn);
            writeByteArray(fo, sym, b);
        }
        fprintf(fo, "struct IslandShaderEntry { int pass; const uint8_t* data; size_t size; };\n");
        fprintf(fo, "static const IslandShaderEntry k_island_4k[31] = {\n");
        for (int pn = 156; pn <= 186; ++pn) {
            fprintf(fo, "  { %d, k_mlfi_4k_pass%d_fp16, sizeof(k_mlfi_4k_pass%d_fp16) },\n", pn, pn, pn);
        }
        fprintf(fo, "};\n");
        fclose(fo);
        printf("Generated %s (31 FP16 island shaders, %zu bytes)\n", outPath.c_str(), total);
        return 0;
    }

    if (mode == "r3opt") {
        static const int kPasses[] = {
            4, 6, 12, 14, 22, 24,
            26, 29, 32, 35, 38, 41, 44, 47,
            50, 57, 59, 63, 65, 67, 69, 71, 73, 75, 77, 79,
            86, 88, 92, 94, 96, 98, 100, 102, 104, 106, 108,
            115, 117, 119, 121, 124, 127, 130, 133, 136, 139, 142, 145,
            154, 156, 166, 186, 188
        };
        size_t total = 0;
        for (int pn : kPasses) {
            std::string p = inDir + "mlfi_4k_pass" + std::to_string(pn) + "_r3opt.dxbc";
            std::vector<uint8_t> b;
            if (!readFile(p, b)) {
                fprintf(stderr, "Missing RDNA3 opt shader: %s\n", p.c_str());
                fclose(fo);
                return 1;
            }
            total += b.size();
            char sym[64];
            snprintf(sym, sizeof(sym), "k_r3opt_pass%d", pn);
            writeByteArray(fo, sym, b);
        }
        fprintf(fo, "struct R3OptEntry { int passId; const uint8_t* data; size_t size; };\n");
        fprintf(fo, "static const R3OptEntry k_r3opt_shaders[] = {\n");
        for (int pn : kPasses) {
            fprintf(fo, "  { %d, k_r3opt_pass%d, sizeof(k_r3opt_pass%d) },\n", pn, pn, pn);
        }
        fprintf(fo, "};\n");
        fclose(fo);
        printf("Generated %s (%zu RDNA3 optimized shaders, %zu bytes)\n",
            outPath.c_str(), sizeof(kPasses) / sizeof(kPasses[0]), total);
        return 0;
    }

    fclose(fo);
    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
