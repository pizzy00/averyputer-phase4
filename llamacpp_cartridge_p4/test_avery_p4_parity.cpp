#include "avery_cartridge.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <exp22_averyputer_p4_super_cartridge.avp> <exp22_avp4_parity_ref.bin>\n", argv[0]);
        return 2;
    }
    avery::AveryCartridgeEngine eng;
    std::string err;
    if (!eng.load_avp(argv[1], &err)) {
        std::fprintf(stderr, "FAIL load_avp: %s\n", err.c_str());
        return 1;
    }
    if (!eng.has_p4()) {
        std::fprintf(stderr, "FAIL has_p4() is false\n");
        return 1;
    }
    std::printf("Loaded AVP4 v%u (cuda=%s, p4=yes)\n", eng.header().version, eng.has_cuda() ? "yes" : "no");

    // Load PAR4 parity ref
    std::ifstream ifs(argv[2], std::ios::binary);
    if (!ifs) { std::fprintf(stderr, "FAIL open parity ref\n"); return 1; }
    char magic[4] = {0};
    uint32_t D = 0;
    float exp_lr = 0, exp_dl = 0, exp_cr = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char *>(&D), 4);
    ifs.read(reinterpret_cast<char *>(&exp_lr), 4);
    ifs.read(reinterpret_cast<char *>(&exp_dl), 4);
    ifs.read(reinterpret_cast<char *>(&exp_cr), 4);
    if (std::memcmp(magic, "PAR4", 4) != 0 || D != eng.header().d_model) {
        std::fprintf(stderr, "FAIL bad PAR4 header\n");
        return 1;
    }
    std::vector<float> x_test(D), exp_b0(D), got_b0(D);
    ifs.read(reinterpret_cast<char *>(x_test.data()), D * 4);
    ifs.read(reinterpret_cast<char *>(exp_b0.data()), D * 4);

    auto * p4 = eng.p4();
    float got_lr = p4->eval_loop_router(x_test.data());
    float got_dl = p4->eval_delim_prob(x_test.data());
    float got_cr = p4->eval_cpu_router(x_test.data());
    p4->eval_loop_bridge_pass(x_test.data(), 0, got_b0.data());

    float e_lr = std::fabs(got_lr - exp_lr);
    float e_dl = std::fabs(got_dl - exp_dl);
    float e_cr = std::fabs(got_cr - exp_cr);
    float e_b0 = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
        float d = std::fabs(got_b0[i] - exp_b0[i]);
        if (d > e_b0) e_b0 = d;
    }
    std::printf("PAR4 loop_router: got=%.6f exp=%.6f err=%.3e\n", got_lr, exp_lr, e_lr);
    std::printf("PAR4 delim_head:  got=%.6f exp=%.6f err=%.3e\n", got_dl, exp_dl, e_dl);
    std::printf("PAR4 cpu_router:  got=%.6f exp=%.6f err=%.3e\n", got_cr, exp_cr, e_cr);
    std::printf("PAR4 bridge_0:    max_err=%.3e\n", e_b0);
    if (e_lr > 1e-4f || e_dl > 1e-4f || e_cr > 1e-4f || e_b0 > 1e-4f) {
        std::fprintf(stderr, "FAIL parity threshold 1e-4 exceeded!\n");
        return 1;
    }

    // 1,000-slot CUDA Drive upload + scan + O(1) delete + .avm round-trip
    std::vector<float> ke(D, 0.0f), ki(D, 0.0f), x0(D, 0.0f), dh0(D, 0.25f);
    for (uint32_t i = 0; i < 1000; ++i) {
        std::fill(ke.begin(), ke.end(), 0.0f);
        std::fill(ki.begin(), ki.end(), 0.0f);
        ke[i % D] = 1.0f;
        ki[(i * 7 + 3) % D] = 1.0f;
        p4->drive_add_direct_test("fact_" + std::to_string(i), ke.data(), ki.data(), x0.data(), dh0.data());
    }
    // Query slot #500
    std::fill(ke.begin(), ke.end(), 0.0f);
    std::fill(ki.begin(), ki.end(), 0.0f);
    ke[500 % D] = 1.0f;
    ki[(500 * 7 + 3) % D] = 1.0f;
    int32_t mid = -1;
    float se = 0, si = 0;
    auto t0 = std::chrono::steady_clock::now();
    p4->drive_query_direct_test(ke.data(), ki.data(), &mid, &se, &si);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::printf("PAR4 Drive 1000-slot GPU scan: match_id=%d (exp 500) se=%.4f si=%.4f lookup=%.1f us\n", mid, se, si, us);
    if (mid != 500) { std::fprintf(stderr, "FAIL drive lookup\n"); return 1; }

    // Delete #500 -> must NOT match!
    p4->drive_delete_by_id(500);
    p4->drive_query_direct_test(ke.data(), ki.data(), &mid, &se, &si);
    std::printf("PAR4 Drive after delete(#500): match_id=%d (exp -1)\n", mid);
    if (mid != -1) { std::fprintf(stderr, "FAIL deleted slot still matched!\n"); return 1; }

    // Save .avm -> clear -> load .avm -> verify #499 exact!
    std::string tmp_avm = "/tmp/par4_drive_test.avm";
    if (!p4->drive_save_avm(tmp_avm, &err)) { std::fprintf(stderr, "FAIL save avm: %s\n", err.c_str()); return 1; }
    p4->drive_clear();
    if (!p4->drive_load_avm(tmp_avm, &err)) { std::fprintf(stderr, "FAIL load avm: %s\n", err.c_str()); return 1; }
    std::remove(tmp_avm.c_str());
    std::fill(ke.begin(), ke.end(), 0.0f);
    std::fill(ki.begin(), ki.end(), 0.0f);
    ke[499 % D] = 1.0f;
    ki[(499 * 7 + 3) % D] = 1.0f;
    p4->drive_query_direct_test(ke.data(), ki.data(), &mid, &se, &si);
    std::printf("PAR4 Drive after AVM reload(#499): match_id=%d (exp 499)\n", mid);
    if (mid != 499) { std::fprintf(stderr, "FAIL AVM reload mismatch!\n"); return 1; }

    // AVP3 FSM block check on Drive
    p4->drive_write_begin("blocked_test");
    std::string bst;
    bool ok_w = p4->drive_write_commit(true, nullptr, &bst);
    std::printf("PAR4 Drive FSM block: ok=%s status=%s\n", ok_w ? "yes" : "no", bst.c_str());
    if (ok_w || bst != "blocked_by_fsm") { std::fprintf(stderr, "FAIL FSM block\n"); return 1; }

    std::printf("ALL PAR4 CHECKS PASSED!\n");
    return 0;
}
