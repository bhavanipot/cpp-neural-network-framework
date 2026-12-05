#pragma once
#include <string>
#include <vector>

namespace nnf {

// one ECG recording: every lead's signal in millivolts
//a lead is one sensor position on the chest; MIT-BIH has 2 per recording
struct EcgRecord {
    size_t rate;                            //measurements per second (360 for MIT-BIH)
    std::vector<std::string> lead_names;    //e.g. {"MLII", "V5"}
    std::vector<std::vector<float>> leads;  //leads[0] is lead 1's signal, one number per measurement, in mV
};

//read a recording in the PhysioNet (WFDB) format, e.g. load_record("data/mitdb/100")
//reads 100.hea (the header) and 100.dat (the signal, stored in "format 212")
//(download MIT-BIH with scripts/download_mitdb.sh)
EcgRecord load_record(const std::string& path);

}  // namespace nnf
