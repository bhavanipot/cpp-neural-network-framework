// How well does find_beats find the heartbeats, from the signal alone?
// Scored the standard way (ANSI/AAMI EC57): one of our beats matches a doctor's beat if it's within
// 0.15 s of it.
//   found: of the doctors' beats, how many we found       (sensitivity)
//   right: of the beats we found, how many were real       (positive predictive value)
// Settings are chosen on the 22 DS1 patients (the training and validation patients). The 22 DS2
// patients (the exam) are only scored with: ./build/detect_beats final
// Download the data first: sh scripts/download_mitdb.sh

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "nnf/ecg.h"

static const std::vector<std::string> ds1 = {"101", "106", "108", "109", "112", "114", "115", "116",
                                             "118", "119", "122", "124", "201", "203", "205", "207",
                                             "208", "209", "215", "220", "223", "230"};
static const std::vector<std::string> ds2 = {"100", "103", "105", "111", "113", "117", "121", "123",
                                             "200", "202", "210", "212", "213", "214", "219", "221",
                                             "222", "228", "231", "232", "233", "234"};

//found % and right %, from the counts
static void print_scores(const nnf::BeatMatch& m) {
    float doctors = static_cast<float>(m.matched + m.missed);
    float ours = static_cast<float>(m.matched + m.extra);
    std::cout << std::fixed << std::setprecision(2)
              << "found " << (doctors > 0 ? 100.0f * static_cast<float>(m.matched) / doctors : 0.0f) << "%, "
              << "right " << (ours > 0 ? 100.0f * static_cast<float>(m.matched) / ours : 0.0f) << "%"
              << "  (missed " << m.missed << ", extra " << m.extra << ")"
              << std::defaultfloat << std::setprecision(6);
}

//score every recording in the list, one line each, then all together
static void score(const std::vector<std::string>& records) {
    nnf::BeatMatch total{0, 0, 0};
    double distance_total = 0.0;  //how far our matched beats are from the doctors', in samples
    size_t distance_count = 0;

    for (size_t r = 0; r < records.size(); ++r) {
        std::string path = "data/mitdb/" + records[r];
        nnf::EcgRecord heart = nnf::load_record(path);
        std::vector<nnf::Label> labels = nnf::load_labels(path);

        //the MLII lead, like load_beats
        size_t lead = 0;
        for (size_t l = 0; l < heart.lead_names.size(); ++l) {
            if (heart.lead_names[l] == "MLII")
                lead = l;
        }

        std::vector<size_t> found = nnf::find_beats(heart.leads[lead], heart.rate);
        nnf::BeatMatch m = nnf::match_beats(found, labels, 54);
        std::cout << "  " << records[r] << ": ";
        print_scores(m);
        std::cout << "\n";
        total.matched += m.matched;
        total.missed += m.missed;
        total.extra += m.extra;

        //for each doctor's beat, our nearest beat, if it's within 0.15 s: how far apart?
        //(the beat network expects its window centred on the doctors' peak, so this matters)
        size_t f = 0;
        for (size_t b = 0; b < labels.size(); ++b) {
            if (nnf::aami_class(labels[b].symbol) < 0)
                continue;
            size_t doctor = labels[b].sample;
            while (f + 1 < found.size() && found[f + 1] <= doctor)
                f += 1;
            size_t best = 54 + 1;
            for (size_t k = f; k < f + 2 && k < found.size(); ++k) {
                size_t apart = found[k] > doctor ? found[k] - doctor : doctor - found[k];
                if (apart < best)
                    best = apart;
            }
            if (best <= 54) {
                distance_total += static_cast<double>(best);
                distance_count += 1;
            }
        }
    }

    std::cout << "  all together: ";
    print_scores(total);
    std::cout << "\n  our peaks are on average " << std::fixed << std::setprecision(1)
              << distance_total / static_cast<double>(distance_count) << " samples ("
              << 1000.0 * distance_total / static_cast<double>(distance_count) / 360.0
              << " ms) from the doctors'\n" << std::defaultfloat << std::setprecision(6);
}

int main(int argc, char** argv) {
    bool final_exam = argc > 1 && std::string(argv[1]) == "final";
    try {
        std::cout << "DS1 (training and validation patients, where settings are chosen):\n";
        score(ds1);
        if (final_exam) {
            std::cout << "\nDS2 (the exam):\n";
            score(ds2);
        }
    } catch (const std::runtime_error& e) {
        std::cout << e.what() << " (run scripts/download_mitdb.sh first)\n";
    }
}
