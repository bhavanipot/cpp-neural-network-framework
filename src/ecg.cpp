#include <cstdint>     //uint16_t, for the checksum
#include <fstream>     //std::ifstream
#include <iterator>    //std::istreambuf_iterator, to read a whole file
#include <sstream>     //std::istringstream, to split header lines into words
#include <stdexcept>   //std::runtime_error
#include "nnf/ecg.h"

//ecg recordings from PhysioNet: a header file (.hea) that says how to read the signal file (.dat)

namespace nnf {

//what the header says about one lead
struct LeadInfo {
    std::string format;   //how the numbers are packed; MIT-BIH uses "212"
    float gain;           //raw units per millivolt, e.g. 200
    int zero;             //the raw value that means 0 mV, e.g. 1024
    int first;            //the first raw value, used to check we read the file right
    int checksum;         //all the raw values added up (kept to 16 bits), also for checking
    std::string name;     //e.g. "MLII"
};

// read one 12-bit number: values above 2047 are negative (12-bit two's complement)
//4095 -> -1, 2048 -> -2048
static int to_signed_12(int value) {
    if (value > 2047)
        return value - 4096;
    return value;
}

// read a recording: the header first, then the signal
EcgRecord load_record(const std::string& path) {
    std::ifstream header(path + ".hea");
    if (!header)
        throw std::runtime_error("load_record: can't open " + path + ".hea");

    //skip comment lines (they start with #) to find the first line:
    //"100 2 360 650000" = name, number of leads, measurements per second, measurements per lead
    std::string line;
    while (std::getline(header, line) && (line.empty() || line[0] == '#')) {}
    std::istringstream first_line(line);
    std::string name;
    size_t lead_count = 0;
    float rate = 0.0f;
    size_t count = 0;
    first_line >> name >> lead_count >> rate >> count;
    if (lead_count == 0 || rate <= 0.0f || count == 0)
        throw std::runtime_error("load_record: " + path + ".hea has a bad first line");

    //one line per lead:
    //"100.dat 212 200 11 1024 995 -22131 0 MLII" = file, format, gain, bits, zero, first value, checksum, block size, name
    std::vector<LeadInfo> info;
    while (info.size() < lead_count && std::getline(header, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream words(line);
        std::string file, gain_word;
        int bits = 0, block_size = 0;
        LeadInfo lead;
        words >> file >> lead.format >> gain_word >> bits >> lead.zero >> lead.first >> lead.checksum >> block_size >> lead.name;
        lead.gain = std::stof(gain_word);  //stof reads the number at the start, e.g. "200" -> 200
        if (lead.format != "212")
            throw std::runtime_error("load_record: only format 212 is supported (MIT-BIH uses it), got " + lead.format);
        info.push_back(lead);
    }
    if (info.size() != lead_count)
        throw std::runtime_error("load_record: " + path + ".hea is missing lead lines");

    //read the whole signal file
    std::ifstream signal(path + ".dat", std::ios::binary);
    if (!signal)
        throw std::runtime_error("load_record: can't open " + path + ".dat");
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(signal)), std::istreambuf_iterator<char>());

    //format 212: every 2 numbers are packed into 3 bytes, 12 bits each
    //  number A = byte 0 + (low 4 bits of byte 1) × 256
    //  number B = byte 2 + (high 4 bits of byte 1) × 256
    //the leads take turns: lead 1, lead 2, lead 1, lead 2, ...
    size_t total = count * lead_count;
    if (bytes.size() < (total + 1) / 2 * 3)
        throw std::runtime_error("load_record: " + path + ".dat is shorter than its header says");

    std::vector<int> raw(total);
    for (size_t pair = 0; pair < (total + 1) / 2; ++pair) {
        int byte0 = bytes[pair * 3];
        int byte1 = bytes[pair * 3 + 1];
        int byte2 = bytes[pair * 3 + 2];
        raw[pair * 2] = to_signed_12(byte0 + (byte1 % 16) * 256);
        if (pair * 2 + 1 < total)
            raw[pair * 2 + 1] = to_signed_12(byte2 + (byte1 / 16) * 256);
    }

    //split the numbers into leads, and turn them into millivolts: (raw - zero) / gain
    //e.g. (995 - 1024) / 200 = -0.145 mV
    EcgRecord record;
    record.rate = static_cast<size_t>(rate);
    for (size_t l = 0; l < lead_count; ++l) {
        record.lead_names.push_back(info[l].name);
        std::vector<float> millivolts(count);
        uint16_t sum = 0;  //adds up the raw values, wrapping around at 65,536 like the header's checksum

        for (size_t i = 0; i < count; ++i) {
            int value = raw[i * lead_count + l];
            millivolts[i] = static_cast<float>(value - info[l].zero) / info[l].gain;
            sum = static_cast<uint16_t>(sum + value);
        }

        //check we decoded the file right: the first value and the checksum must match the header
        if (raw[l] != info[l].first || sum != static_cast<uint16_t>(info[l].checksum))
            throw std::runtime_error("load_record: " + path + ".dat doesn't match its header (first value or checksum)");

        record.leads.push_back(millivolts);
    }

    return record;
}

}  // namespace nnf
