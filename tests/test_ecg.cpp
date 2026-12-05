// Tests for reading ECG recordings (MIT-BIH, PhysioNet's WFDB format).
// Run with: cmake --build build && ctest --test-dir build --output-on-failure

#include <cstdio>     //std::remove
#include <fstream>
#include <stdexcept>
#include <string>
#include "test_helpers.h"  //fail, check_number, check_tensor, report
#include "nnf/ecg.h"

//write a tiny recording: 2 leads, 3 measurements each, header plus signal
//the signal, as raw numbers:
//  lead 1:  995, 1024, 1224    -> (raw - 1024) / 200 = -0.145, 0, 1 mV
//  lead 2: 1011,   -1,  824    ->                     -0.065, -5.125, -1 mV
//checksums (each lead's raw numbers added up): 995 + 1024 + 1224 = 3243, 1011 - 1 + 824 = 1834
static void write_tiny_record(const std::string& format, int checksum1, size_t count) {
    std::ofstream header("tiny-ecg.hea");
    header << "# a comment line, skipped\n";
    header << "tiny-ecg 2 360 " << count << "\n";
    header << "tiny-ecg.dat " << format << " 200 11 1024 995 " << checksum1 << " 0 MLII\n";
    header << "tiny-ecg.dat " << format << " 200 11 1024 1011 1834 0 V5\n";

    //format 212: each pair (A, B) is 3 bytes: A's low 8 bits, then B's top 4 bits and A's top 4 bits, then B's low 8 bits
    //  (995, 1011)  = (0x3E3, 0x3F3) -> E3 33 F3
    //  (1024, -1)   = (0x400, 0xFFF) -> 00 F4 FF   (-1 is stored as 4095 = 0xFFF)
    //  (1224, 824)  = (0x4C8, 0x338) -> C8 34 38
    std::ofstream signal("tiny-ecg.dat", std::ios::binary);
    unsigned char bytes[] = {0xE3, 0x33, 0xF3,
                             0x00, 0xF4, 0xFF,
                             0xC8, 0x34, 0x38};
    for (unsigned char b : bytes) {
        signal.put(static_cast<char>(b));
    }
}

static void test_load_record() {
    write_tiny_record("212", 3243, 3);
    nnf::EcgRecord record = nnf::load_record("tiny-ecg");

    check_number("ecg rate", record.rate, 360.0f);
    check_number("ecg lead count", record.leads.size(), 2.0f);
    if (record.lead_names.size() != 2 || record.lead_names[0] != "MLII" || record.lead_names[1] != "V5")
        fail("ecg lead names should be MLII and V5");

    //lead 1: 995, 1024, 1224 -> -0.145, 0, 1 mV
    check_number("ecg lead 1 count", record.leads[0].size(), 3.0f);
    check_number("ecg lead 1 first", record.leads[0][0], -0.145f, 1e-6f);
    check_number("ecg lead 1 second", record.leads[0][1], 0.0f, 1e-6f);
    check_number("ecg lead 1 third", record.leads[0][2], 1.0f, 1e-6f);

    //lead 2: 1011, -1, 824 -> -0.065, -5.125, -1 mV (the -1 checks negative 12-bit numbers)
    check_number("ecg lead 2 first", record.leads[1][0], -0.065f, 1e-6f);
    check_number("ecg lead 2 negative", record.leads[1][1], -5.125f, 1e-6f);
    check_number("ecg lead 2 third", record.leads[1][2], -1.0f, 1e-6f);
}

static void test_bad_records() {
    //a recording that doesn't exist
    try {
        nnf::load_record("no-such-record");
        fail("load_record with a missing file should throw");
    } catch (const std::runtime_error&) {}

    //a format we don't read
    write_tiny_record("16", 3243, 3);
    try {
        nnf::load_record("tiny-ecg");
        fail("load_record with format 16 should throw");
    } catch (const std::runtime_error&) {}

    //a wrong checksum: the numbers don't match the header, so something was read wrong
    write_tiny_record("212", 1234, 3);
    try {
        nnf::load_record("tiny-ecg");
        fail("load_record with a wrong checksum should throw");
    } catch (const std::runtime_error&) {}

    //the header says 4 measurements, but the file only has 3
    write_tiny_record("212", 3243, 4);
    try {
        nnf::load_record("tiny-ecg");
        fail("load_record with a short signal file should throw");
    } catch (const std::runtime_error&) {}
}

int main() {
    test_load_record();
    test_bad_records();

    //tidy up the tiny files
    std::remove("tiny-ecg.hea");
    std::remove("tiny-ecg.dat");
    return report();
}
