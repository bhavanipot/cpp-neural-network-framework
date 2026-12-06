// Draw a few seconds of a heart recording from MIT-BIH in the terminal.
// Download the data first: sh scripts/download_mitdb.sh
// Run: ./build/show_ecg            (recording 100, from the start)
//      ./build/show_ecg 208 60     (recording 208, starting 60 seconds in)

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "nnf/ecg.h"

int main(int argc, char** argv) {
    std::string name = argc > 1 ? argv[1] : "100";
    size_t start_second = argc > 2 ? std::stoul(argv[2]) : 0;

    try {
        nnf::EcgRecord record = nnf::load_record("data/mitdb/" + name);
        const std::vector<float>& signal = record.leads[0];

        std::cout << "recording " << name << ": " << record.leads.size() << " leads (";
        for (size_t l = 0; l < record.lead_names.size(); ++l) {
            std::cout << (l > 0 ? ", " : "") << record.lead_names[l];
        }
        std::cout << "), " << record.rate << " measurements per second, "
                  << signal.size() / record.rate / 60 << " minutes\n";

        //3 seconds of lead 1 = 1,080 numbers, squeezed into 90 columns of 12 numbers each
        size_t columns = 90;
        size_t rows = 15;
        size_t start = start_second * record.rate;
        size_t length = 3 * record.rate;
        if (start + length > signal.size())
            throw std::runtime_error("the recording is shorter than that");
        size_t per_column = length / columns;

        //each column covers 12 numbers: keep the lowest and highest, so short spikes still show
        std::vector<float> low(columns), high(columns);
        float bottom = signal[start], top = signal[start];
        for (size_t c = 0; c < columns; ++c) {
            low[c] = signal[start + c * per_column];
            high[c] = low[c];
            for (size_t i = 0; i < per_column; ++i) {
                float value = signal[start + c * per_column + i];
                if (value < low[c]) low[c] = value;
                if (value > high[c]) high[c] = value;
            }
            if (low[c] < bottom) bottom = low[c];
            if (high[c] > top) top = high[c];
        }

        //draw from the top row down: # where the signal passes through that row
        std::cout << "lead " << record.lead_names[0] << ", " << start_second << " to " << start_second + 3
                  << " seconds (" << top << " mV at the top, " << bottom << " mV at the bottom)\n";
        for (size_t r = 0; r < rows; ++r) {
            float row_top = top - (top - bottom) * r / rows;
            float row_bottom = top - (top - bottom) * (r + 1) / rows;
            for (size_t c = 0; c < columns; ++c) {
                std::cout << (high[c] >= row_bottom && low[c] <= row_top ? '#' : ' ');
            }
            std::cout << "\n";
        }

        //under the drawing: the cardiologists' label for each beat, in the column where it is
        std::vector<nnf::Label> labels = nnf::load_labels("data/mitdb/" + name);
        std::string marks(columns, ' ');
        for (size_t i = 0; i < labels.size(); ++i) {
            if (labels[i].sample >= start && labels[i].sample < start + length)
                marks[(labels[i].sample - start) / per_column] = labels[i].symbol;
        }
        std::cout << marks << "\n";
        std::cout << "the tall spikes are heartbeats (the R peaks), with their labels underneath\n";
        std::cout << "(N = normal, V = from the lower heart, A = early, + = rhythm change; more in docs/ecg)\n";
    } catch (const std::exception& e) {
        std::cout << e.what() << " (run scripts/download_mitdb.sh first)\n";
    }
}
