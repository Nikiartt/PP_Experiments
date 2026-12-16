#include <ROOT/RDataFrame.hxx>
#include <ROOT/RVec.hxx>
#include <fstream>
#include <string>
#include <map>
#include <memory>
#include <regex>
#include <vector>
#include <cmath>
#include <sstream>
#include <chrono>
#include <iostream>
#include <unordered_set>
#include <iomanip>
#include <set>
#include <random>
#include <TFile.h>
#include <TTree.h>
#include <TParameter.h>
#include <filesystem>

static std::string LOG_FILE = "log.txt";
using Clock = std::chrono::steady_clock;
static Clock::time_point EXECUTION_START_TIME = Clock::now();

void resetLog()
{
    namespace fs = std::filesystem;
    const fs::path logDirectory{"NN_logs"};
    fs::create_directories(logDirectory);

    const std::regex pattern(R"(^logNN([0-9]+)\.txt$)");
    unsigned long long highestIndex = 0;

    for (const auto& entry : fs::directory_iterator(logDirectory)) {
        if (!entry.is_regular_file()) continue;

        std::smatch match;
        const std::string filename = entry.path().filename().string();
        if (std::regex_match(filename, match, pattern))
            highestIndex = std::max(highestIndex, std::stoull(match[1].str()));
    }

    const unsigned long long nextIndex = highestIndex + 1;
    LOG_FILE = (logDirectory / ("logNN" + std::to_string(nextIndex) + ".txt")).string();

    std::ofstream output(LOG_FILE, std::ios::trunc);
    if (!output)
        throw std::runtime_error("Cannot create NN log file: " + LOG_FILE);

    output << "Drell-Yan NN run " << nextIndex << "\n\n";
}
void resetExecutionTimer() { EXECUTION_START_TIME = Clock::now(); }
double getElapsedSeconds() { return std::chrono::duration<double>(Clock::now() - EXECUTION_START_TIME).count(); }
void logElapsedTime(const std::string& s) { std::ofstream(LOG_FILE, std::ios::app) << s << " elapsed time: " << getElapsedSeconds() << " s\n"; }
void logLine(const std::string& s) { std::ofstream(LOG_FILE, std::ios::app) << s << '\n'; }

template <typename T>
void logValue(const std::string& n, const T& v) { std::ofstream(LOG_FILE, std::ios::app) << n << ": " << v << '\n'; }


// From docker loading
// real    1m54.871s
// user    1m48.303s
// sys     0m3.923s
#if defined(__CLING__)
R__ADD_INCLUDE_PATH(/opt/libtorch/include)
R__ADD_INCLUDE_PATH(/opt/libtorch/include/torch/csrc/api/include)
R__ADD_LIBRARY_PATH(/opt/libtorch/lib)
R__LOAD_LIBRARY(/opt/libtorch/lib/libc10.so)
R__LOAD_LIBRARY(/opt/libtorch/lib/libtorch_cpu.so)
R__LOAD_LIBRARY(/opt/libtorch/lib/libtorch.so)
#endif

// After importing only separate libraries
// real    1m40.241s
// user    1m36.702s
// sys     0m3.531s
#include "ml_dy.C"

std::vector<std::string> loadFileList(const std::string& fileListPath, bool devMode, size_t devNFiles)
{
    std::ifstream input(fileListPath);
    if (!input) throw std::runtime_error("Cannot open ROOT file list: " + fileListPath);

    std::vector<std::string> files;
    std::string path;

    while (std::getline(input, path)) {
        while (!path.empty() && std::isspace(static_cast<unsigned char>(path.back())))
            path.pop_back();

        if (path.empty()) continue;

        // std::unique_ptr<TFile> testFile(TFile::Open(path.c_str(), "READ"));//Sometime s the cern storage have missing files and then we have to skip them.
        // if (!testFile || testFile->IsZombie()) { logLine("Skipping inaccessible ROOT file: " + path); continue; }

        files.push_back(path);

        if (devMode && files.size() >= devNFiles)
            break;
    }

    if (files.empty())
        throw std::runtime_error("No ROOT files found in: " + fileListPath);

    return files;
}

///FILTERING FUNCTIONS///
using ROOT::RDF::RNode;
using ROOT::VecOps::RVec;

float dphi(float a, float b) {
    return std::atan2(std::sin(a - b), std::cos(a - b));
}

float openingAngle3D(float eta1, float phi1, float eta2, float phi2) {
    const float c = std::clamp(
        (std::cos(dphi(phi1, phi2)) + std::sinh(eta1) * std::sinh(eta2)) /
        (std::cosh(eta1) * std::cosh(eta2)), -1.0f, 1.0f);
    return std::acos(c);
}

RNode filterHltIsoMu24(RNode df) {
    return df.Filter("HLT_IsoMu24", "HLT_IsoMu24");
}

RNode filterAtLeastTwoMuons(RNode df) {
    return df.Filter([](const RVec<float>& muPt) { return muPt.size() >= 2; },
                     {"Muon_pt"}, "At least two muons");
}

RNode filterGlobalMuons(RNode df) {
    return df.Define("GlobalMuonPairs", [](const RVec<float>& muPt, const RVec<Bool_t>& muIsGlobal) {
        RVec<int> pairs;
        for (size_t i = 0; i < muPt.size(); ++i) {
            if (!muIsGlobal[i]) continue;
            for (size_t k = i + 1; k < muPt.size(); ++k) {
                if (!muIsGlobal[k]) continue;
                pairs.push_back(static_cast<int>(i));
                pairs.push_back(static_cast<int>(k));
            }
        }
        return pairs;
    }, {"Muon_pt", "Muon_isGlobal"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"GlobalMuonPairs"}, "Global muons");
}

RNode filterMuonEta(RNode df) {
    return df.Define("EtaMuonPairs", [](const RVec<int>& pairs, const RVec<float>& muEta) {
        RVec<int> result;
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], k = pairs[p + 1];
            if (std::abs(muEta[i]) >= 2.4f || std::abs(muEta[k]) >= 2.4f) continue;
            result.push_back(i);
            result.push_back(k);
        }
        return result;
    }, {"GlobalMuonPairs", "Muon_eta"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"EtaMuonPairs"}, "Muon eta");
}

RNode filterOppositeChargeMuons(RNode df) {
    return df.Define("OppositeChargeMuonPairs", [](const RVec<int>& pairs, const RVec<int>& muCharge) {
        RVec<int> result;
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], k = pairs[p + 1];
            if (muCharge[i] * muCharge[k] >= 0) continue;
            result.push_back(i);
            result.push_back(k);
        }
        return result;
    }, {"EtaMuonPairs", "Muon_charge"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"OppositeChargeMuonPairs"}, "Opposite charge");
}

RNode filterMuonPt(RNode df) {
    return df.Define("PtMuonPairs", [](const RVec<int>& pairs, const RVec<float>& muPt) {
        RVec<int> result;
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], k = pairs[p + 1];
            const float leadPt = std::max(muPt[i], muPt[k]);
            const float subPt = std::min(muPt[i], muPt[k]);
            if (leadPt <= 22.f || subPt <= 10.f) continue;
            result.push_back(i);
            result.push_back(k);
        }
        return result;
    }, {"OppositeChargeMuonPairs", "Muon_pt"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"PtMuonPairs"}, "Muon pT");
}

RNode filterTriggerMuonId(RNode df) {
    return df.Define("MuonTriggerObjects", [](const RVec<int>& trigId) {
        RVec<int> result;
        for (size_t j = 0; j < trigId.size(); ++j)
            if (std::abs(trigId[j]) == 13) result.push_back(static_cast<int>(j));
        return result;
    }, {"TrigObj_id"})
    .Filter([](const RVec<int>& objects) { return !objects.empty(); },
            {"MuonTriggerObjects"}, "Trigger PDG ID");
}

RNode filterTriggerMuonPt(RNode df) {
    return df.Define("PtMuonTriggerObjects", [](const RVec<int>& objects, const RVec<float>& trigPt) {
        RVec<int> result;
        for (const int j : objects)
            if (trigPt[j] > 20.f) result.push_back(j);
        return result;
    }, {"MuonTriggerObjects", "TrigObj_pt"})
    .Filter([](const RVec<int>& objects) { return !objects.empty(); },
            {"PtMuonTriggerObjects"}, "Trigger pT");
}

RNode filterMuonTriggerDeltaR(RNode df) {
    return df.Filter([](const RVec<int>& pairs,
                        const RVec<float>& muEta,
                        const RVec<float>& muPhi,
                        const RVec<int>& triggerObjects,
                        const RVec<float>& trigEta,
                        const RVec<float>& trigPhi) {
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], k = pairs[p + 1];
            for (const int j : triggerObjects) {
                const float dPhi1 = dphi(muPhi[i], trigPhi[j]);
                const float dEta1 = muEta[i] - trigEta[j];
                const float dR2_1 = dEta1 * dEta1 + dPhi1 * dPhi1;

                const float dPhi2 = dphi(muPhi[k], trigPhi[j]);
                const float dEta2 = muEta[k] - trigEta[j];
                const float dR2_2 = dEta2 * dEta2 + dPhi2 * dPhi2;

                if (dR2_1 < 0.01f || dR2_2 < 0.01f) return true;
            }
        }
        return false;
    }, {"PtMuonPairs", "Muon_eta", "Muon_phi", "PtMuonTriggerObjects", "TrigObj_eta", "TrigObj_phi"},
       "Muon-trigger DeltaR");
}

RNode filterMuonStations(RNode df) {
    return df.Define("StationMuonPairs", [](const RVec<float>& pt, const RVec<int>& nStations) {
        RVec<int> pairs;
        for (size_t i = 0; i < pt.size(); ++i) {
            if (nStations[i] <= 1) continue;
            for (size_t j = i + 1; j < pt.size(); ++j) {
                if (nStations[j] <= 1) continue;
                pairs.push_back(static_cast<int>(i));
                pairs.push_back(static_cast<int>(j));
            }
        }
        return pairs;
    }, {"Muon_pt", "Muon_nStations"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"StationMuonPairs"}, "Muon stations");
}

RNode filterMuonTrackerLayers(RNode df) {
    return df.Define("TrackerLayerMuonPairs", [](const RVec<int>& pairs, const RVec<int>& nTrackerLayers) {
        RVec<int> result;
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], j = pairs[p + 1];
            if (nTrackerLayers[i] <= 5 || nTrackerLayers[j] <= 5) continue;
            result.push_back(i);
            result.push_back(j);
        }
        return result;
    }, {"StationMuonPairs", "Muon_nTrackerLayers"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"TrackerLayerMuonPairs"}, "Tracker layers");
}

RNode filterMuonDxy(RNode df) {
    return df.Define("DxyMuonPairs", [](const RVec<int>& pairs, const RVec<float>& dxy) {
        RVec<int> result;
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], j = pairs[p + 1];
            if (std::abs(dxy[i]) >= 0.2f || std::abs(dxy[j]) >= 0.2f) continue;
            result.push_back(i);
            result.push_back(j);
        }
        return result;
    }, {"TrackerLayerMuonPairs", "Muon_dxy"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"DxyMuonPairs"}, "Muon dxy");
}

RNode filterMuonPtUncertainty(RNode df) {
    return df.Define("PtErrorMuonPairs", [](const RVec<int>& pairs, const RVec<float>& pt, const RVec<float>& ptErr) {
        RVec<int> result;
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], j = pairs[p + 1];
            if (pt[i] <= 0.f || pt[j] <= 0.f) continue;
            if (ptErr[i] / pt[i] >= 0.3f || ptErr[j] / pt[j] >= 0.3f) continue;
            result.push_back(i);
            result.push_back(j);
        }
        return result;
    }, {"DxyMuonPairs", "Muon_pt", "Muon_ptErr"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"PtErrorMuonPairs"}, "Muon pT uncertainty");
}

RNode filterMuonTrackerIsolation(RNode df) {
    return df.Define("IsolatedMuonPairs", [](const RVec<int>& pairs, const RVec<float>& tkRelIso) {
        RVec<int> result;
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], j = pairs[p + 1];
            if (tkRelIso[i] >= 0.1f || tkRelIso[j] >= 0.1f) continue;
            result.push_back(i);
            result.push_back(j);
        }
        return result;
    }, {"PtErrorMuonPairs", "Muon_tkRelIso"})
    .Filter([](const RVec<int>& pairs) { return !pairs.empty(); },
            {"IsolatedMuonPairs"}, "Tracker isolation");
}

RNode filterCosmicMuons(RNode df) {
    return df.Filter([](const RVec<int>& pairs,
                        const RVec<float>& eta,
                        const RVec<float>& phi) {
        for (size_t p = 0; p < pairs.size(); p += 2) {
            const int i = pairs[p], j = pairs[p + 1];
            if (std::abs(3.14159265358979323846f -
                         openingAngle3D(eta[i], phi[i], eta[j], phi[j])) > 0.005f)
                return true;
        }
        return false;
    }, {"IsolatedMuonPairs", "Muon_eta", "Muon_phi"}, "Cosmic ray rejection");
}

//Full filter used to filter events from the real CMS data but it is not used for DY MC data set since all the events in the CM are already DY. So no sence to apply filer. It is good for filtering the jets.
//Jis tiesiog labai gerai išmeta W+Jets ir QCD foną, bet palieka beveik visą top-antitop, WW, WZ ir t.t.
RNode fullMuonFilter(RNode df) {
    df = filterHltIsoMu24(df);
    df = filterAtLeastTwoMuons(df);
    df = filterGlobalMuons(df);
    df = filterMuonEta(df);
    df = filterOppositeChargeMuons(df);
    df = filterMuonPt(df);
    df = filterTriggerMuonId(df);
    df = filterTriggerMuonPt(df);
    df = filterMuonTriggerDeltaR(df);

    df = filterMuonStations(df);
    df = filterMuonTrackerLayers(df);
    df = filterMuonDxy(df);
    df = filterMuonPtUncertainty(df);
    df = filterMuonTrackerIsolation(df);
    df = filterCosmicMuons(df);
    return df;
}

//This is more smaller filter only for DY MC data set. We leave only triger pT an n: kadangi detektoriaus geometrija ir trigeris yra dalykai, kurie paveikia visus duomenis
RNode HLT_IsoMu24_pT_n_filter(RNode df) {
    return df
        .Filter("HLT_IsoMu24", "HLT_IsoMu24")
        .Filter([](const RVec<float>& pt, const RVec<float>& eta) {
            for (size_t i = 0; i < pt.size(); ++i)
                for (size_t j = i + 1; j < pt.size(); ++j) {
                    if (std::abs(eta[i]) >= 2.4f || std::abs(eta[j]) >= 2.4f) continue;
                    const float leadPt = std::max(pt[i], pt[j]);
                    const float subPt = std::min(pt[i], pt[j]);
                    if (leadPt >= 24.f && subPt > 6.f) return true;
                }
            return false;
        }, {"Muon_pt", "Muon_eta"}, "Muon pT and eta");
}

RNode makeMuonAndDimuonKinematicsDataFrame(RNode df) {
    return df.Define("LeadingSubleadingMuonKinematics",
            [](const RVec<float>& pt, const RVec<float>& eta, const RVec<float>& phi) {
                int lead = -1, sub = -1;

                for (size_t i = 0; i < pt.size(); ++i) {
                    if (lead < 0 || pt[i] > pt[lead]) {
                        sub = lead;
                        lead = i;
                    } else if (sub < 0 || pt[i] > pt[sub]) {
                        sub = i;
                    }
                }

                if (lead < 0 || sub < 0)
                    return RVec<float>{-1.f, 0.f, 0.f, -1.f, 0.f, 0.f};

                return RVec<float>{
                    pt[lead], eta[lead], phi[lead],
                    pt[sub], eta[sub], phi[sub]
                };
            },
            {"Muon_pt", "Muon_eta", "Muon_phi"}
        )
        .Define("LeadingMuon_pt", "LeadingSubleadingMuonKinematics[0]")
        .Define("LeadingMuon_eta", "LeadingSubleadingMuonKinematics[1]")
        .Define("LeadingMuon_phi", "LeadingSubleadingMuonKinematics[2]")
        .Define("SubleadingMuon_pt", "LeadingSubleadingMuonKinematics[3]")
        .Define("SubleadingMuon_eta", "LeadingSubleadingMuonKinematics[4]")
        .Define("SubleadingMuon_phi", "LeadingSubleadingMuonKinematics[5]")
        .Filter("LeadingMuon_pt > 0.f && SubleadingMuon_pt > 0.f")
        .Define("DimuonKinematics",
            [](float leadPt, float leadEta, float leadPhi,
               float subPt, float subEta, float subPhi) {
                const ROOT::Math::PtEtaPhiMVector muLead(leadPt, leadEta, leadPhi, 0.105658f);
                const ROOT::Math::PtEtaPhiMVector muSub(subPt, subEta, subPhi, 0.105658f);
                const ROOT::Math::PtEtaPhiMVector dimuon = muLead + muSub;

                return ROOT::RVecF{
                    static_cast<float>(dimuon.M()),
                    static_cast<float>(dimuon.Pt()),
                    static_cast<float>(dimuon.Rapidity()),
                    static_cast<float>(dimuon.Phi())
                };
            },
            {
                "LeadingMuon_pt",
                "LeadingMuon_eta",
                "LeadingMuon_phi",
                "SubleadingMuon_pt",
                "SubleadingMuon_eta",
                "SubleadingMuon_phi"
            }
        )
        .Define("Dimuon_mass", "DimuonKinematics[0]")
        .Define("Dimuon_pt", "DimuonKinematics[1]")
        .Define("Dimuon_rapidity", "DimuonKinematics[2]")
        .Define("Dimuon_phi", "DimuonKinematics[3]")
        .Filter("Dimuon_mass > 0.f");
}

///FILTERING FUNCTIONS END///

// Indexing Start
struct EventKey {
    UInt_t fileId;
    UInt_t run;
    UInt_t lumi;
    ULong64_t event;

    bool operator==(const EventKey& other) const noexcept {
        return fileId == other.fileId &&
               run == other.run &&
               lumi == other.lumi &&
               event == other.event;
    }
};

ULong64_t mix64(ULong64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

ULong64_t makeEventIndex(UInt_t fileId, UInt_t run, UInt_t lumi, ULong64_t event)
{
    ULong64_t h = mix64(event);
    h ^= mix64((static_cast<ULong64_t>(fileId) << 32) | run);
    h ^= mix64(lumi);
    return mix64(h);
}

struct EventKeyHash {
    std::size_t operator()(const EventKey& key) const noexcept {
        return static_cast<std::size_t>(
            makeEventIndex(key.fileId, key.run, key.lumi, key.event)
        );
    }
};
// Indexing end
struct BdtDataFrame {
    ROOT::RDF::RNode df;
    std::vector<std::string> features;
};

BdtDataFrame NormalizeToBdtDataFrame(ROOT::RDF::RNode df, size_t maxMuons)
{
    using ROOT::VecOps::RVec;

    auto node = df
        .Define("MuonOrder", [](const RVec<float>& pt) {
            RVec<size_t> order(pt.size());
            for (size_t i = 0; i < pt.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pt[a] > pt[b]; });
            return order;
        }, {"Muon_pt"})
        .Define("MuonCount", [](const RVec<float>& pt) { return static_cast<float>(pt.size()); }, {"Muon_pt"})
        .Define("HLT_IsoMu24_f", [](bool value) { return value ? 1.f : 0.f; }, {"HLT_IsoMu24"})
        .Define("TriggerMuonSummary", [](const RVec<int>& id, const RVec<float>& pt, const RVec<float>& eta, const RVec<float>& phi,
                                        const RVec<float>& muEta, const RVec<float>& muPhi) {
            float hasTrigger = 0.f, maxPt = 0.f, minDR2 = 100.f;
            for (size_t j = 0; j < id.size(); ++j) if (std::abs(id[j]) == 13) {
                hasTrigger = 1.f; maxPt = std::max(maxPt, pt[j]);
                for (size_t i = 0; i < muEta.size(); ++i) {
                    const float dp = dphi(muPhi[i], phi[j]), de = muEta[i] - eta[j];
                    minDR2 = std::min(minDR2, de * de + dp * dp);
                }
            }
            return RVec<float>{hasTrigger, minDR2, maxPt};
        }, {"TrigObj_id", "TrigObj_pt", "TrigObj_eta", "TrigObj_phi", "Muon_eta", "Muon_phi"})
        .Define("HasMuonTrigger", "TriggerMuonSummary[0]")
        .Define("MinMuonTriggerDeltaR2", "TriggerMuonSummary[1]")
        .Define("MaxMuonTriggerPt", "TriggerMuonSummary[2]");

    std::vector<std::string> features = {"MuonCount", "HLT_IsoMu24_f", "MET_pt", "HasMuonTrigger", "MinMuonTriggerDeltaR2", "MaxMuonTriggerPt"};

    const std::vector<std::pair<std::string, std::string>> fields = {
        {"pt", "Muon_pt"}, {"eta", "Muon_eta"}, {"charge", "Muon_charge"}, {"isGlobal", "Muon_isGlobal"},
        {"nStations", "Muon_nStations"}, {"nTrackerLayers", "Muon_nTrackerLayers"}, {"dxy", "Muon_dxy"},
        {"ptErr", "Muon_ptErr"}, {"tkRelIso", "Muon_tkRelIso"}
    };

    for (size_t i = 0; i < maxMuons; ++i) {
        const std::string exists = "Muon" + std::to_string(i) + "_exists";
        node = node.Define(exists, "MuonOrder.size() > " + std::to_string(i) + " ? 1.f : 0.f"); features.push_back(exists);

        for (const auto& [field, source] : fields) {
            const std::string name = "Muon" + std::to_string(i) + "_" + field;
            const std::string expression = "MuonOrder.size() > " + std::to_string(i) +
                " ? static_cast<float>(" + source + "[MuonOrder[" + std::to_string(i) + "]]) : 0.f";
            node = node.Define(name, expression); features.push_back(name);
        }
    }

    return {node, features};
}


std::vector<std::string> getBdtFeatureNames(size_t maxMuons) {
    std::vector<std::string> f = {"MuonCount", "HLT_IsoMu24_f", "MET_pt", "HasMuonTrigger", "MinMuonTriggerDeltaR2", "MaxMuonTriggerPt"};
    const std::vector<std::string> fields = {"exists", "pt", "eta", "charge", "isGlobal", "nStations", "nTrackerLayers", "dxy", "ptErr", "tkRelIso"};

    for (size_t i = 0; i < maxMuons; ++i)
        for (const auto& field : fields) f.push_back("Muon" + std::to_string(i) + "_" + field);

    return f;
}

bool isDiscreteSmoteFeature(const std::string& name)
{
    return name == "MuonCount" || name == "HLT_IsoMu24_f" ||
           name == "HasMuonTrigger" ||
           name.find("_exists") != std::string::npos ||
           name.find("_charge") != std::string::npos ||
           name.find("_isGlobal") != std::string::npos ||
           name.find("_nStations") != std::string::npos ||
           name.find("_nTrackerLayers") != std::string::npos;
}

struct SmoteRow {
    std::vector<Float_t> values;
    bool isSignal = false;
    ULong64_t index = 0;
};

void CreateSmoteTrainingFile(
    ROOT::RDF::RNode source,
    const std::vector<std::string>& features,
    const std::string& outputFile,
    size_t kNeighbors,
    double targetSignalToBackgroundRatio,
    unsigned randomSeed)
{
    if (features.empty() || kNeighbors == 0)
        throw std::runtime_error("SMOTE needs features and at least one neighbor");
    if (!std::isfinite(targetSignalToBackgroundRatio) ||
        targetSignalToBackgroundRatio <= 0.0 ||
        targetSignalToBackgroundRatio > 1.0)
        throw std::runtime_error("SMOTE target ratio must be in (0, 1]");

    std::vector<ROOT::RDF::RResultPtr<std::vector<Float_t>>> columns;
    for (const auto& feature : features) {
        if (!source.HasColumn(feature))
            throw std::runtime_error("SMOTE training input is missing feature: " + feature);
        columns.emplace_back(source.Take<Float_t>(feature));
    }
    auto labels = source.Take<bool>("IsDyProcess");
    auto indices = source.Take<ULong64_t>("Index");

    std::vector<ROOT::RDF::RResultHandle> actions;
    for (auto& column : columns) actions.emplace_back(column);
    actions.emplace_back(labels);
    actions.emplace_back(indices);
    ROOT::RDF::RunGraphs(actions);

    std::vector<SmoteRow> rows;
    std::vector<size_t> trueRows, falseRows;

    for (size_t r = 0; r < labels->size(); ++r) {
        SmoteRow row;
        row.values.resize(features.size());
        row.isSignal = labels->at(r);
        row.index = indices->at(r);

        bool finite = true;
        for (size_t f = 0; f < features.size(); ++f) {
            row.values[f] = columns[f]->at(r);
            finite = finite && std::isfinite(row.values[f]);
        }
        if (!finite) continue;

        const size_t storedRow = rows.size();
        rows.push_back(std::move(row));
        if (rows.back().isSignal) trueRows.push_back(storedRow);
        else falseRows.push_back(storedRow);
    }

    if (trueRows.empty() || falseRows.empty())
        throw std::runtime_error("SMOTE input must contain both classes");

    const double currentRatio =
        static_cast<double>(trueRows.size()) / falseRows.size();

    std::vector<size_t> smoteRows;
    bool syntheticIsSignal = false;
    size_t targetClassCount = 0;

    if (currentRatio < targetSignalToBackgroundRatio) {
        smoteRows = trueRows;
        syntheticIsSignal = true;
        targetClassCount = static_cast<size_t>(std::ceil(
            targetSignalToBackgroundRatio * falseRows.size()));
    } else if (currentRatio > targetSignalToBackgroundRatio) {
        smoteRows = falseRows;
        syntheticIsSignal = false;
        targetClassCount = static_cast<size_t>(std::ceil(
            trueRows.size() / targetSignalToBackgroundRatio));
    }

    const size_t syntheticCount =
        targetClassCount > smoteRows.size() ? targetClassCount - smoteRows.size() : 0;

    std::vector<double> mean(features.size(), 0.0), scale(features.size(), 1.0);
    for (const auto& row : rows)
        for (size_t f = 0; f < features.size(); ++f)
            mean[f] += row.values[f];
    for (double& value : mean) value /= static_cast<double>(rows.size());

    for (size_t f = 0; f < features.size(); ++f) {
        double variance = 0.0;
        for (const auto& row : rows) {
            const double delta = row.values[f] - mean[f];
            variance += delta * delta;
        }
        scale[f] = std::max(1e-6, std::sqrt(variance / rows.size()));
    }

    std::vector<std::vector<size_t>> nearest(smoteRows.size());
    if (syntheticCount > 0) {
        if (kNeighbors >= smoteRows.size())
            throw std::runtime_error("SMOTE k must be smaller than the class being oversampled");

        for (size_t i = 0; i < smoteRows.size(); ++i) {
            std::vector<std::pair<double, size_t>> distances;
            distances.reserve(smoteRows.size() - 1);

            for (size_t j = 0; j < smoteRows.size(); ++j) {
                if (i == j) continue;
                double distance2 = 0.0;
                for (size_t f = 0; f < features.size(); ++f) {
                    const double delta =
                        (rows[smoteRows[i]].values[f] - rows[smoteRows[j]].values[f]) / scale[f];
                    distance2 += delta * delta;
                }
                distances.emplace_back(distance2, j);
            }

            std::partial_sort(
                distances.begin(), distances.begin() + kNeighbors, distances.end(),
                [](const auto& a, const auto& b) {
                    return a.first < b.first || (a.first == b.first && a.second < b.second);
                });
            for (size_t n = 0; n < kNeighbors; ++n)
                nearest[i].push_back(distances[n].second);
        }
    }

    TFile output(outputFile.c_str(), "RECREATE");
    if (output.IsZombie())
        throw std::runtime_error("Cannot create SMOTE training file: " + outputFile);
    output.cd();

    TTree tree("Events", "SMOTE training data");
    std::vector<Float_t> branchValues(features.size(), 0.0f);
    Bool_t label = false;
    ULong64_t index = 0;

    for (size_t f = 0; f < features.size(); ++f)
        tree.Branch(features[f].c_str(), &branchValues[f]);
    tree.Branch("IsDyProcess", &label);
    tree.Branch("Index", &index);

    auto fillRow = [&](const std::vector<Float_t>& values, bool isSignal, ULong64_t rowIndex) {
        std::copy(values.begin(), values.end(), branchValues.begin());
        label = static_cast<Bool_t>(isSignal);
        index = rowIndex;
        tree.Fill();
    };

    std::unordered_set<ULong64_t> usedIndices;
    for (const auto& row : rows) {
        usedIndices.insert(row.index);
        fillRow(row.values, row.isSignal, row.index);
    }

    std::mt19937_64 rng(randomSeed);
    std::uniform_int_distribution<size_t> chooseBase(0, smoteRows.size() - 1);
    std::uniform_int_distribution<size_t> chooseNeighbor(0, kNeighbors - 1);
    std::uniform_real_distribution<double> interpolate(0.0, 1.0);

    for (size_t n = 0; n < syntheticCount; ++n) {
        const size_t baseLocal = chooseBase(rng);
        const auto& base = rows[smoteRows[baseLocal]];
        const auto& neighbor = rows[smoteRows[nearest[baseLocal][chooseNeighbor(rng)]]];
        const double alpha = interpolate(rng);

        std::vector<Float_t> synthetic(features.size());
        for (size_t f = 0; f < features.size(); ++f) {
            synthetic[f] = isDiscreteSmoteFeature(features[f])
                ? base.values[f]
                : static_cast<Float_t>(base.values[f] + alpha * (neighbor.values[f] - base.values[f]));
        }

        ULong64_t syntheticIndex = mix64(
            static_cast<ULong64_t>(randomSeed) ^
            (static_cast<ULong64_t>(n) + 0x9e3779b97f4a7c15ULL));
        while (!usedIndices.insert(syntheticIndex).second)
            syntheticIndex = mix64(syntheticIndex + 1ULL);

        fillRow(synthetic, syntheticIsSignal, syntheticIndex);
    }

    tree.Write();
    output.Close();

    logValue("SMOTE training rows before augmentation", rows.size());
    logValue("SMOTE synthetic true rows added", syntheticCount);
    logValue("SMOTE training file", outputFile);
}

//REAL DATA LUMINOSITY NORMALIZATION FOR PROPER COMPARISON START
using LumiRange = std::pair<unsigned, unsigned>;
using GoodLumiMap = std::map<unsigned, std::vector<LumiRange>>;
using RunLumiKey = std::pair<UInt_t, UInt_t>;
using LumiTable = std::map<RunLumiKey, double>;

std::vector<std::string> splitCsv(const std::string& line)
{
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) fields.push_back(field);
    return fields;
}

UInt_t parseCsvId(const std::string& value)
{
    return static_cast<UInt_t>(std::stoul(value.substr(0, value.find(':'))));
}

ROOT::RDF::RNode filterLuminosity(ROOT::RDF::RNode df, const std::string& fileName)
{
    std::ifstream f(fileName); // Reading the full JSON file
    std::string s((std::istreambuf_iterator<char>(f)), {});//This opens the JSON file and reads the whole file into one string called s.

    auto good = std::make_shared<GoodLumiMap>();
    std::regex pairRegex(R"(\[(\d+)\s*,\s*(\d+)\])");

    size_t i = 0;
    while ((i = s.find('"', i)) != std::string::npos) {
        size_t j = s.find('"', i + 1);
        unsigned run = std::stoul(s.substr(i + 1, j - i - 1));

        i = s.find('[', j);
        size_t start = i;
        int depth = 0;

        do {
            if (s[i] == '[') ++depth;
            if (s[i] == ']') --depth;
            ++i;
        } while (depth > 0 && i < s.size());

        std::string block = s.substr(start, i - start);

        for (std::sregex_iterator it(block.begin(), block.end(), pairRegex), end; it != end; ++it) {
            unsigned first = std::stoul((*it)[1]);
            unsigned last = std::stoul((*it)[2]);
            (*good)[run].push_back({first, last});
        }
    }

    logValue("Good JSON run count", good->size()); 
    if (!good->empty()) { 
        logValue("First JSON run", good->begin()->first);
        logValue("First JSON run lumi-range count", good->begin()->second.size());
    }

    return df.Filter(
        [good](UInt_t run, UInt_t lumi) {
            GoodLumiMap::const_iterator it = good->find(run);
            if (it == good->end()) return false;

            for (const LumiRange& range : it->second) {
                if (lumi >= range.first && lumi <= range.second) return true;
            }

            return false;
        },
        {"run", "luminosityBlock"}
    );
}

LumiTable loadRecordedLuminosity(const std::string& path){
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open luminosity CSV: " + path);

    LumiTable table;
    std::string line;
    size_t runCol = 0, lumiCol = 0, recordedCol = 0;
    bool headerFound = false;

    while (std::getline(input, line)) {
        if (line.rfind("#run:fill", 0) == 0) {
            const auto columns = splitCsv(line.substr(1));

            const auto columnIndex = [&columns](const std::string& name) {
                const auto it = std::find(columns.begin(), columns.end(), name);
                if (it == columns.end()) throw std::runtime_error("Missing CSV column: " + name);
                return static_cast<size_t>(std::distance(columns.begin(), it));
            };

            runCol = columnIndex("run:fill");
            lumiCol = columnIndex("ls");
            recordedCol = columnIndex("recorded(/fb)");
            headerFound = true;
            continue;
        }

        if (line.empty() || line.front() == '#') continue;
        if (!headerFound) throw std::runtime_error("Luminosity CSV header was not found.");

        const auto fields = splitCsv(line);
        if (fields.size() <= std::max({runCol, lumiCol, recordedCol})) continue;

        table[{parseCsvId(fields[runCol]), parseCsvId(fields[lumiCol])}] =
            std::stod(fields[recordedCol]);
    }

    if (table.empty()) throw std::runtime_error("No luminosity values found in: " + path);
    return table;
}

double calculateIntegratedLuminosityFb(const std::vector<std::string>& realFiles, const std::string& jsonPath, const std::string& LuminosityCsvPath){
    auto encodedKeys = filterLuminosity(ROOT::RDataFrame("LuminosityBlocks", realFiles),jsonPath)
    .Define(
        "runLumiKey",
        [](UInt_t run, UInt_t lumi) {return (static_cast<ULong64_t>(run) << 32) | lumi;},
        {"run", "luminosityBlock"}
    )
    .Take<ULong64_t>("runLumiKey");

    const std::set<ULong64_t> uniqueKeys(encodedKeys->begin(), encodedKeys->end());
    if (uniqueKeys.empty()) throw std::runtime_error("No certified luminosity blocks were found.");

    const LumiTable table = loadRecordedLuminosity(LuminosityCsvPath);
    /*
    Something like this LumiTable table looks like
    {
        {(281613, 101), 0.000001612},
        {(281613, 102), 0.000012216},
        {(284044,  30), 0.000143724}...
    }
    */
    double luminosityFb = 0.0;
    for (const ULong64_t key : uniqueKeys) {
        const RunLumiKey runLumi{
            static_cast<UInt_t>(key >> 32),
            static_cast<UInt_t>(key)
        };
        const auto it = table.find(runLumi);

        if (it == table.end()) {
            throw std::runtime_error("Missing luminosity for run " + std::to_string(runLumi.first) + ", luminosity block " + std::to_string(runLumi.second));
        }
        luminosityFb += it->second;
    }

    logValue("Unique certified luminosity blocks", uniqueKeys.size());
    logValue("Integrated luminosity [fb^-1]", luminosityFb);

    return luminosityFb;
}

double calculateNormalization(const std::string& sampleName, const std::vector<std::string>& files, double crossSectionPb, double integratedLuminosityFb)
{
    ROOT::RDataFrame runsDf("Runs", files);
    const double sumGenWeight = *runsDf.Sum<double>("genEventSumw");

    if (sumGenWeight == 0.0) {
        throw std::runtime_error("Zero genEventSumw for sample: " + sampleName);
    }

    const double scale =
        crossSectionPb * integratedLuminosityFb * 1000.0 / sumGenWeight;

    logValue(sampleName + " cross section [pb]", crossSectionPb);
    logValue(sampleName + " sum gen weights", sumGenWeight);
    logValue(sampleName + " normalization", scale);

    return scale;
}

struct MlFractionPlotSpec {
    std::string name, column, title, xTitle;
    int bins;
    double xMin, xMax;
};

struct MlFractionSample {
    UInt_t id;
    std::string name;
    int color;
};


using GraphFloatVec = ROOT::VecOps::RVec<Float_t>;
using GraphIntVec = ROOT::VecOps::RVec<Int_t>;
using GraphBoolVec = ROOT::VecOps::RVec<Bool_t>;
using GraphByteVec = ROOT::VecOps::RVec<UChar_t>;

void GraphCheckSizes(const std::string& collection, std::size_t expected,
                     std::initializer_list<std::size_t> sizes)
{
    for (const auto size : sizes)
        if (size != expected)
            throw std::runtime_error("Mismatched " + collection + " branch lengths");
}

float GraphFinite(float value)
{
    return std::isfinite(value) ? value : 0.0f;
}

void GraphAppendNode(float pt, float eta, float phi, float mass, float charge,
                     float isolation, float idScore, float tagScore, float auxiliary,
                     GraphFloatVec& features)
{
    pt = GraphFinite(pt);
    eta = GraphFinite(eta);
    phi = GraphFinite(phi);
    mass = GraphFinite(mass);

    for (const float value : {
             pt, eta, std::sin(phi), std::cos(phi), mass, charge,
             isolation, idScore, tagScore, auxiliary})
        features.push_back(GraphFinite(value));
}

GraphIntVec GraphBuildNodeTypes(
    const GraphFloatVec& muPt, const GraphFloatVec& elePt,
    const GraphFloatVec& jetPt, const GraphFloatVec& photonPt,
    const GraphFloatVec& tauPt)
{
    GraphIntVec types;
    types.reserve(muPt.size() + elePt.size() + jetPt.size() +
                  photonPt.size() + tauPt.size());
    for (std::size_t i = 0; i < muPt.size(); ++i) types.push_back(0);
    for (std::size_t i = 0; i < elePt.size(); ++i) types.push_back(1);
    for (std::size_t i = 0; i < jetPt.size(); ++i) types.push_back(2);
    for (std::size_t i = 0; i < photonPt.size(); ++i) types.push_back(3);
    for (std::size_t i = 0; i < tauPt.size(); ++i) types.push_back(4);
    return types;
}

GraphFloatVec GraphBuildNodeFeatures(
    const GraphFloatVec& muPt, const GraphFloatVec& muEta,
    const GraphFloatVec& muPhi, const GraphFloatVec& muMass,
    const GraphIntVec& muCharge, const GraphFloatVec& muIso,
    const GraphBoolVec& muMediumId, const GraphFloatVec& muDxy,
    const GraphFloatVec& elePt, const GraphFloatVec& eleEta,
    const GraphFloatVec& elePhi, const GraphFloatVec& eleMass,
    const GraphIntVec& eleCharge, const GraphFloatVec& eleIso,
    const GraphIntVec& eleCutBased, const GraphBoolVec& eleConvVeto,
    const GraphFloatVec& eleDxy,
    const GraphFloatVec& jetPt, const GraphFloatVec& jetEta,
    const GraphFloatVec& jetPhi, const GraphFloatVec& jetMass,
    const GraphIntVec& jetId, const GraphFloatVec& jetBtag,
    const GraphFloatVec& jetQgl,
    const GraphFloatVec& photonPt, const GraphFloatVec& photonEta,
    const GraphFloatVec& photonPhi, const GraphFloatVec& photonMass,
    const GraphFloatVec& photonIso, const GraphIntVec& photonCutBased,
    const GraphBoolVec& photonElectronVeto, const GraphFloatVec& photonR9,
    const GraphFloatVec& tauPt, const GraphFloatVec& tauEta,
    const GraphFloatVec& tauPhi, const GraphFloatVec& tauMass,
    const GraphIntVec& tauCharge, const GraphFloatVec& tauIso,
    const GraphByteVec& tauDeepTau, const GraphIntVec& tauDecayMode)
{
    GraphCheckSizes("Muon", muPt.size(), {
        muEta.size(), muPhi.size(), muMass.size(), muCharge.size(),
        muIso.size(), muMediumId.size(), muDxy.size()
    });
    GraphCheckSizes("Electron", elePt.size(), {
        eleEta.size(), elePhi.size(), eleMass.size(), eleCharge.size(),
        eleIso.size(), eleCutBased.size(), eleConvVeto.size(), eleDxy.size()
    });
    GraphCheckSizes("Jet", jetPt.size(), {
        jetEta.size(), jetPhi.size(), jetMass.size(), jetId.size(),
        jetBtag.size(), jetQgl.size()
    });
    GraphCheckSizes("Photon", photonPt.size(), {
        photonEta.size(), photonPhi.size(), photonMass.size(), photonIso.size(),
        photonCutBased.size(), photonElectronVeto.size(), photonR9.size()
    });
    GraphCheckSizes("Tau", tauPt.size(), {
        tauEta.size(), tauPhi.size(), tauMass.size(), tauCharge.size(),
        tauIso.size(), tauDeepTau.size(), tauDecayMode.size()
    });

    GraphFloatVec features;
    const std::size_t nodeCount =
        muPt.size() + elePt.size() + jetPt.size() + photonPt.size() + tauPt.size();
    features.reserve(nodeCount * 10);

    for (std::size_t i = 0; i < muPt.size(); ++i)
        GraphAppendNode(muPt[i], muEta[i], muPhi[i], muMass[i], muCharge[i],
                        muIso[i], muMediumId[i], 0.0f, muDxy[i], features);
    for (std::size_t i = 0; i < elePt.size(); ++i)
        GraphAppendNode(elePt[i], eleEta[i], elePhi[i], eleMass[i], eleCharge[i],
                        eleIso[i], eleCutBased[i], eleConvVeto[i], eleDxy[i], features);
    for (std::size_t i = 0; i < jetPt.size(); ++i)
        GraphAppendNode(jetPt[i], jetEta[i], jetPhi[i], jetMass[i], 0.0f,
                        0.0f, jetId[i], jetBtag[i], jetQgl[i], features);
    for (std::size_t i = 0; i < photonPt.size(); ++i)
        GraphAppendNode(photonPt[i], photonEta[i], photonPhi[i], photonMass[i], 0.0f,
                        photonIso[i], photonCutBased[i], photonElectronVeto[i],
                        photonR9[i], features);
    for (std::size_t i = 0; i < tauPt.size(); ++i)
        GraphAppendNode(tauPt[i], tauEta[i], tauPhi[i], tauMass[i], tauCharge[i],
                        tauIso[i], tauDeepTau[i], 0.0f, tauDecayMode[i], features);

    return features;
}

GraphIntVec GraphBuildEdgeSources(const GraphIntVec& nodeTypes)
{
    GraphIntVec result;
    for (std::size_t src = 0; src < nodeTypes.size(); ++src)
        for (std::size_t dst = 0; dst < nodeTypes.size(); ++dst)
            if (src != dst) result.push_back(static_cast<Int_t>(src));
    return result;
}

GraphIntVec GraphBuildEdgeDestinations(const GraphIntVec& nodeTypes)
{
    GraphIntVec result;
    for (std::size_t src = 0; src < nodeTypes.size(); ++src)
        for (std::size_t dst = 0; dst < nodeTypes.size(); ++dst)
            if (src != dst) result.push_back(static_cast<Int_t>(dst));
    return result;
}

GraphFloatVec GraphBuildEdgeFeatures(
    const GraphIntVec& nodeTypes, const GraphFloatVec& nodeFeatures)
{
    constexpr std::size_t width = 10;
    if (nodeFeatures.size() != nodeTypes.size() * width)
        throw std::runtime_error("Graph node feature length does not match node count");

    GraphFloatVec result;
    result.reserve(nodeTypes.size() * (nodeTypes.size() - 1) * 4);

    for (std::size_t src = 0; src < nodeTypes.size(); ++src) {
        for (std::size_t dst = 0; dst < nodeTypes.size(); ++dst) {
            if (src == dst) continue;

            const std::size_t a = src * width;
            const std::size_t b = dst * width;
            const float dEta = nodeFeatures[a + 1] - nodeFeatures[b + 1];
            const float sinDPhi =
                nodeFeatures[a + 2] * nodeFeatures[b + 3] -
                nodeFeatures[a + 3] * nodeFeatures[b + 2];
            const float cosDPhi =
                nodeFeatures[a + 3] * nodeFeatures[b + 3] +
                nodeFeatures[a + 2] * nodeFeatures[b + 2];
            const float dPhi = std::atan2(sinDPhi, cosDPhi);
            result.insert(result.end(), {
                dEta, std::sin(dPhi), std::cos(dPhi),
                std::sqrt(dEta * dEta + dPhi * dPhi)
            });
        }
    }
    return result;
}

GraphFloatVec GraphBuildGlobalFeatures(
    Float_t metPt, Float_t metPhi, Int_t goodVertices, Float_t rho)
{
    const float phi = GraphFinite(metPhi);
    return {GraphFinite(metPt), std::sin(phi), std::cos(phi),
            static_cast<float>(goodVertices), GraphFinite(rho)};
}

ROOT::RDF::RNode GraphAddColumns(ROOT::RDF::RNode df)
{
    return df
        .Define("node_type", GraphBuildNodeTypes,
            {"Muon_pt", "Electron_pt", "Jet_pt", "Photon_pt", "Tau_pt"})
        .Define("node_features", GraphBuildNodeFeatures, {
            "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge",
            "Muon_pfRelIso04_all", "Muon_mediumId", "Muon_dxy",
            "Electron_pt", "Electron_eta", "Electron_phi", "Electron_mass",
            "Electron_charge", "Electron_miniPFRelIso_all", "Electron_cutBased",
            "Electron_convVeto", "Electron_dxy",
            "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass", "Jet_jetId",
            "Jet_btagDeepFlavB", "Jet_qgl",
            "Photon_pt", "Photon_eta", "Photon_phi", "Photon_mass",
            "Photon_pfRelIso03_all", "Photon_cutBased", "Photon_electronVeto",
            "Photon_r9",
            "Tau_pt", "Tau_eta", "Tau_phi", "Tau_mass", "Tau_charge",
            "Tau_rawIso", "Tau_idDeepTau2017v2p1VSjet", "Tau_decayMode"
        })
        .Define("edge_src", GraphBuildEdgeSources, {"node_type"})
        .Define("edge_dst", GraphBuildEdgeDestinations, {"node_type"})
        .Define("edge_features", GraphBuildEdgeFeatures, {"node_type", "node_features"})
        .Define("global_features", GraphBuildGlobalFeatures,
            {"MET_pt", "MET_phi", "PV_npvsGood", "fixedGridRhoFastjetAll"});
}

void PrintTreeEntryCounts(const std::string& heading,
                          const std::string& treeName,
                          const std::vector<std::string>& paths)
{
    std::cout << heading << '\n';
    for (const auto& path : paths) {
        std::unique_ptr<TFile> file(TFile::Open(path.c_str(), "READ"));
        if (!file || file->IsZombie())
            throw std::runtime_error("Cannot count events in: " + path);

        auto* tree = dynamic_cast<TTree*>(file->Get(treeName.c_str()));
        if (!tree)
            throw std::runtime_error("Missing tree " + treeName + " in: " + path);

        std::cout << "  " << path << ": " << tree->GetEntries() << " events\n";
    }
}

void GraphWriteMetadata(const std::string& path)
{
    std::unique_ptr<TFile> file(TFile::Open(path.c_str(), "UPDATE"));
    if (!file || file->IsZombie())
        throw std::runtime_error("Cannot write graph metadata: " + path);

    file->cd();
    TNamed("NodeTypeCodes", "0=Muon;1=Electron;2=Jet;3=Photon;4=Tau").Write();
    TNamed("NodeFeatureOrder",
        "pt,eta,sinPhi,cosPhi,mass,charge,isolation,idScore,tagScore,auxiliary").Write();
    TNamed("EdgeFeatureOrder",
        "deltaEta,sinDeltaPhi,cosDeltaPhi,deltaR; directed complete graph; no self edges").Write();
    TNamed("GlobalFeatureOrder",
        "MET_pt,sinMETPhi,cosMETPhi,PV_npvsGood,fixedGridRhoFastjetAll").Write();
    TParameter<int>("NodeFeatureWidth", 10).Write();
    TParameter<int>("EdgeFeatureWidth", 4).Write();
    TParameter<int>("GlobalFeatureWidth", 5).Write();
}

template <typename ValidationSelector>
void SaveGraphFiles(
    ROOT::RDF::RNode selectedTraining,
    ROOT::RDF::RNode testingNode,
    const std::string& trainPath,
    const std::string& validationPath,
    const std::string& testPath,
    ValidationSelector selectValidation)
{
    gSystem->mkdir("MlTemp/GraphDY_Integrated", true);

    const std::vector<std::string> graphColumns = {
        "node_type", "node_features", "edge_src", "edge_dst", "edge_features",
        "global_features", "IsDyProcess", "IsTraining", "FILE_CLASSIFICATOR",
        "SourceFileId", "genWeight", "run", "luminosityBlock", "event", "Index"
    };

    auto graphTraining = GraphAddColumns(selectedTraining.Filter(
        [selectValidation](ULong64_t index) { return !selectValidation(index); },
        {"Index"}));
    auto graphValidation = GraphAddColumns(
        selectedTraining.Filter(selectValidation, {"Index"}));
    auto graphTesting = GraphAddColumns(testingNode);

    ROOT::RDF::RSnapshotOptions options;
    options.fLazy = true;
    options.fCompressionAlgorithm = ROOT::RCompressionSetting::EAlgorithm::kLZ4;
    options.fCompressionLevel = 4;

    auto savedTrain = graphTraining.Snapshot(
        "GraphEvents", trainPath, graphColumns, options);
    auto savedValidation = graphValidation.Snapshot(
        "GraphEvents", validationPath, graphColumns, options);
    auto savedTest = graphTesting.Snapshot(
        "GraphEvents", testPath, graphColumns, options);

    ROOT::RDF::RunGraphs(std::vector<ROOT::RDF::RResultHandle>{
        savedTrain, savedValidation, savedTest
    });

    for (const auto& path : {trainPath, validationPath, testPath})
        GraphWriteMetadata(path);

    PrintTreeEntryCounts("Graph event counts:", "GraphEvents", {trainPath, validationPath, testPath});

    std::cout << "Saved direct graph datasets:\n"
              << "  " << trainPath << '\n'
              << "  " << validationPath << '\n'
              << "  " << testPath << '\n';
}


// void createMlMcRealDataFractionPlots(
//     ROOT::RDF::RNode savedEvaluation,
//     ROOT::RDF::RNode realTestData,
//     const std::vector<double>& mcScales,
//     double trainingFraction)
// {
//     if (mcScales.size() != 9)
//         throw std::runtime_error("Expected normalization scales for 9 MC sources");
//     if (trainingFraction < 0.0 || trainingFraction >= 1.0)
//         throw std::runtime_error("trainingFraction must be in the range [0, 1)");

//     const double testSplitCorrection = 1.0 / (1.0 - trainingFraction);
//     const std::vector<MlFractionSample> samples = {
//         {1, "main_dy", kAzure - 9},
//         {2, "ttbar", kOrange - 3},
//         {3, "single_top_tw", kGreen + 2},
//         {4, "single_antitop_tw", kSpring - 6},
//         {5, "ww", kViolet - 6},
//         {6, "wz", kMagenta - 7},
//         {7, "zz", kRed - 7},
//         {8, "wjets", kCyan - 6},
//         {9, "qcd_pt20to30", kGray + 1}
//     };

//     const std::vector<MlFractionPlotSpec> specs = {
//         {"LeadingMuon_pt", "LeadingMuon_pt", "Leading muon pT", "Leading muon pT [GeV]", 100, 0, 140},
//         {"LeadingMuon_eta", "LeadingMuon_eta", "Leading muon eta", "Leading muon eta", 100, -2.4, 2.4},
//         {"LeadingMuon_phi", "LeadingMuon_phi", "Leading muon phi", "Leading muon phi [rad]", 100, -3.2, 3.2},
//         {"SubleadingMuon_pt", "SubleadingMuon_pt", "Subleading muon pT", "Subleading muon pT [GeV]", 100, 0, 140},
//         {"SubleadingMuon_eta", "SubleadingMuon_eta", "Subleading muon eta", "Subleading muon eta", 100, -2.4, 2.4},
//         {"SubleadingMuon_phi", "SubleadingMuon_phi", "Subleading muon phi", "Subleading muon phi [rad]", 100, -3.2, 3.2},
//         {"Dimuon_mass", "Dimuon_mass", "Dimuon invariant mass", "Dimuon mass [GeV]", 100, 50, 150},
//         {"Dimuon_pt", "Dimuon_pt", "Dimuon pT", "Dimuon pT [GeV]", 100, 0, 200},
//         {"Dimuon_rapidity", "Dimuon_rapidity", "Dimuon rapidity", "Dimuon rapidity", 100, -3, 3},
//         {"Dimuon_phi", "Dimuon_phi", "Dimuon phi", "Dimuon phi [rad]", 100, -3.2, 3.2},
//         {"Muon_pt", "Muon_pt", "Muon pT", "Muon pT [GeV]", 100, 0, 140}
//     };

//     auto realPlot = makeMuonAndDimuonKinematicsDataFrame(
//         HLT_IsoMu24_pT_n_filter(realTestData));

//     auto mcPlot = makeMuonAndDimuonKinematicsDataFrame(
//         HLT_IsoMu24_pT_n_filter(savedEvaluation))
//         .Define("sampleNormalization",
//             [mcScales, testSplitCorrection](UInt_t sourceId) {
//                 if (sourceId < 1 || sourceId > mcScales.size())
//                     throw std::runtime_error("Invalid FILE_CLASSIFICATOR in saved MC data");
//                 return mcScales[sourceId - 1] * testSplitCorrection;
//             }, {"FILE_CLASSIFICATOR"})
//         .Define("eventWeight", "static_cast<double>(genWeight) * sampleNormalization");

//     struct Plot {
//         MlFractionPlotSpec spec;
//         ROOT::RDF::RResultPtr<TH1D> realHist;
//         std::vector<ROOT::RDF::RResultPtr<TH1D>> mcHists;
//     };

//     std::vector<Plot> plots;
//     std::vector<ROOT::RDF::RResultHandle> handles;

//     for (const auto& spec : specs) {
//         const std::string title = spec.title + ";" + spec.xTitle + ";Events";
//         const std::string realName = "ml_real_" + spec.name;
//         auto realHist = realPlot.Histo1D(
//             {realName.c_str(), title.c_str(), spec.bins, spec.xMin, spec.xMax},
//             spec.column);

//         std::vector<ROOT::RDF::RResultPtr<TH1D>> mcHists;
//         for (const auto& sample : samples) {
//             auto sourceDf = mcPlot.Filter(
//                 [sourceId = sample.id](UInt_t id) { return id == sourceId; },
//                 {"FILE_CLASSIFICATOR"});
//             const std::string mcName = "ml_mc_" + sample.name + "_" + spec.name;
//             mcHists.push_back(sourceDf.Histo1D(
//                 {mcName.c_str(), title.c_str(), spec.bins, spec.xMin, spec.xMax},
//                 spec.column, "eventWeight"));
//         }

//         handles.emplace_back(realHist);
//         for (auto& hist : mcHists) handles.emplace_back(hist);
//         plots.push_back({spec, realHist, mcHists});
//     }

//     ROOT::RDF::RunGraphs(handles);
//     gSystem->mkdir("Images", true);

//     for (auto& plot : plots) {
//         plot.realHist->Scale(testSplitCorrection);
//         plot.realHist->SetStats(false);
//         plot.realHist->SetMarkerStyle(20);
//         plot.realHist->SetMarkerSize(0.8);
//         plot.realHist->SetLineColor(kBlack);

//         TCanvas canvas(("mlCanvas_" + plot.spec.name).c_str(), "MC and real data", 1200, 1000);
//         TPad upperPad(("mlUpper_" + plot.spec.name).c_str(), "histograms", 0.0, 0.30, 1.0, 1.0);
//         TPad ratioPad(("mlRatio_" + plot.spec.name).c_str(), "MC / data", 0.0, 0.0, 1.0, 0.30);

//         upperPad.SetLeftMargin(0.14);
//         upperPad.SetRightMargin(0.05);
//         upperPad.SetTopMargin(0.08);
//         upperPad.SetBottomMargin(0.02);
//         ratioPad.SetLeftMargin(0.14);
//         ratioPad.SetRightMargin(0.05);
//         ratioPad.SetTopMargin(0.03);
//         ratioPad.SetBottomMargin(0.35);
//         upperPad.Draw();
//         ratioPad.Draw();
//         upperPad.cd();

//         THStack mcStack(("mlStack_" + plot.spec.name).c_str(),
//                         (plot.spec.title + ";" + plot.spec.xTitle + ";Events").c_str());
//         TLegend legend(0.66, 0.58, 0.94, 0.91);
//         legend.SetBorderSize(0);
//         legend.SetFillStyle(0);

//         TH1D totalMc(*plot.mcHists.front().GetPtr());
//         totalMc.SetDirectory(nullptr);
//         totalMc.Reset();

//         for (size_t i = 0; i < plot.mcHists.size(); ++i) {
//             TH1D* hist = plot.mcHists[i].GetPtr();
//             hist->SetFillColor(samples[i].color);
//             hist->SetLineColor(kBlack);
//             hist->SetLineWidth(1);
//             hist->SetStats(false);
//             mcStack.Add(hist);
//             totalMc.Add(hist);
//             legend.AddEntry(hist, samples[i].name.c_str(), "f");
//         }

//         const double maxY = std::max(plot.realHist->GetMaximum(), totalMc.GetMaximum());
//         mcStack.SetMinimum(0.0);
//         mcStack.SetMaximum(maxY > 0.0 ? maxY * 1.35 : 1.0);
//         mcStack.Draw("HIST");
//         mcStack.GetXaxis()->SetLabelSize(0.0);
//         mcStack.GetXaxis()->SetTitleSize(0.0);
//         mcStack.GetYaxis()->SetTitle("Events");
//         plot.realHist->Draw("E1 SAME");
//         legend.AddEntry(plot.realHist.GetPtr(), "Real data", "lep");
//         legend.Draw();

//         ratioPad.cd();
//         TH1D ratio(totalMc);
//         ratio.SetDirectory(nullptr);
//         ratio.SetName(("mlRatioHist_" + plot.spec.name).c_str());
//         ratio.SetTitle("");
//         ratio.SetStats(false);
//         ratio.Divide(plot.realHist.GetPtr());
//         ratio.SetMinimum(0.0);
//         ratio.SetMaximum(2.0);
//         ratio.SetLineColor(kBlack);
//         ratio.SetLineWidth(2);
//         ratio.GetYaxis()->SetTitle("MC / Data");
//         ratio.GetYaxis()->SetNdivisions(505);
//         ratio.GetYaxis()->SetTitleSize(0.10);
//         ratio.GetYaxis()->SetTitleOffset(0.55);
//         ratio.GetYaxis()->SetLabelSize(0.085);
//         ratio.GetXaxis()->SetTitle(plot.spec.xTitle.c_str());
//         ratio.GetXaxis()->SetTitleSize(0.12);
//         ratio.GetXaxis()->SetTitleOffset(1.10);
//         ratio.GetXaxis()->SetLabelSize(0.095);
//         ratio.Draw("HIST");

//         TLine unityLine(ratio.GetXaxis()->GetXmin(), 1.0,
//                         ratio.GetXaxis()->GetXmax(), 1.0);
//         unityLine.SetLineColor(kGray + 2);
//         unityLine.SetLineStyle(2);
//         unityLine.SetLineWidth(2);
//         unityLine.Draw("SAME");

//         canvas.Modified();
//         canvas.Update();
//         const std::string output = "Images/ML_comparison_" + plot.spec.name + ".png";
//         canvas.SaveAs(output.c_str());
//         logValue("ML MC/data comparison plot saved", output);
//     }
// }

//PYTORCH INSTALATION
// Check the environment
// uname -m
// root-config --version
// root-config --cflags

// Download and extract LibTorch
// cd /work
// curl -fL --retry 3 -o libtorch-2.6.0.zip \
//   'https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.6.0%2Bcpu.zip' &&
// python3 -m zipfile -e libtorch-2.6.0.zip /work

// Verify the files
// ls -l /work/libtorch/include/torch/csrc/api/include/torch/torch.h
// ls -l /work/libtorch/lib/{libtorch.so,libtorch_cpu.so,libc10.so}
// cat /work/libtorch/build-version

// Configure the current terminal session
// export LIBTORCH=/work/libtorch
// export ROOT_INCLUDE_PATH="$LIBTORCH/include:$LIBTORCH/include/torch/csrc/api/include${ROOT_INCLUDE_PATH:+:$ROOT_INCLUDE_PATH}"
// export LD_LIBRARY_PATH="$LIBTORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

// Test LibTorch inside ROOT
// root -l -b -q \
//   -e 'if (gSystem->Load("libc10.so") < 0 || gSystem->Load("libtorch_cpu.so") < 0 || gSystem->Load("libtorch.so") < 0) gSystem->Exit(1);' \
//   -e '#include <torch/torch.h>' \
//   -e 'std::cout << torch::ones({2, 3}) << std::endl;'

// docker exec -u root cmscloud sh -c 'mkdir -p /opt && cp -a /work/libtorch /opt/'


//REAL DATA LUMINOSITY NORMALIZATION FOR PROPER COMPARISON END

//
// docker desktop start --detach
// docker stats cmscloud
//docker stop cmscloud OR //exit
// docker start -ai cmscloud
// root -l -b -q -e '.L ML.C' -e 'MlRun()'

// notepad $env:USERPROFILE\.wslconfig
// [wsl2]
// memory=10GB
// processors=6
// swap=4GB
// wsl --shutdown
void MlRun()
{
    std::cout << "MlRun started\n" << std::flush;
    resetExecutionTimer();
    resetLog();
    gSystem->mkdir("MlTemp", true);

    const unsigned int numberOfThreads = 8;
    // ROOT::EnableImplicitMT(numberOfThreads); //The blocks are processed concurrently, and ROOT explicitly says there is no guarantee about processing order. It also specifically warns that under implicit MT, rdfentry_ does not correspond to the original TTree/TChain entry number, and operations such as Take() do not preserve original ordering. SO DONT USE PARALELISM!

    const bool DevelopmentMode = true;
    const size_t DevelopmentFilesPerSample = 4;
    // const bool UsePreparedData = true; // false = create training/testing ROOT files, true = load them
    const double trainingFraction = 0.70;
    const std::string DyMainFilesPath = "dy_mc_main_xrootd_files.txt";// DY MONTE CARLO https://opendata.cern.ch/record/35671 
    const double DatasetUsagePercentage = 50.00;
    const double ValidationUsagePercentage = 20.00; // Percent of the selected training sample.
    const double EvaluationUsagePercentage = 100.00;
    const double HistogramUsagePercentage = 100.00;
    const double FalseHistogramUsagePercentage = 100.00;//Percentage of evaluated non-DY predictions used for model_false histograms.

    const std::string RealDataFilesPath = "files-recid-30563.txt"; //REAL CMS DATA https://opendata.cern.ch/record/30563, Goes directly into evaluation
    const size_t DevelopmentRealDataFiles = 4;
    const std::string JsonLuminosityPath = "Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON_MuonPhys.txt";
    const std::string LuminosityCsvPath = "Run2016H_MuonPhys_lumibyls.csv";
    
    //Parameters adjustment
    //START LOG 26/27+-
    // 2026-09-14 I set training data to 20 % and the PRECISION increased to 0.626127 (one percent acheived 68% PRECISION)
    // I increase the numberOfTrees to 40 from 30
    //increasing the  maximumDepth to 10 resi PRECISION TO 72, 15 - Precision: 0.754252
    //reduced in log32 the trees amount to 20 and the precision fall by 2-3 percents (to 0.827597)
    //log33 increased baggedSampleFraction from 0.2 to 0.4 but the percents dropped by 1.7 percent
    //log 34 reduced baggedSampleFraction 0.10 and this increased precision by 2 percents to 0.Precision: 0.843439
    //LOG 35 REDUCED THE baggedSampleFraction 0.10 to 0.05 and the precision rised to Precision: 0.857084
    //LOG 36 baggedSampleFraction = 0.01 CRASHED PRECISION TO PRECISION: 0.835005 . (So baggedSampleFraction 0.05 is the best)
    //Log 37 increased the numberOfCuts to 30 and the precision rised to Precision: 0.863429 (baggedSampleFraction was 0.05)
    //Log 38 tryed to reduce the minimumNodeSizePercent to 0.001 (from 0.005) No significant changes.
    //LOG 41 increased the training data to 10 percents and the precision dropped to 82 percents.

    const std::vector<std::string> BackgroundFilesPaths = {
        "Background_dataset_files/ttbar_xrootd_files.txt",
        "Background_dataset_files/single_top_tw_xrootd_files.txt",
        "Background_dataset_files/single_antitop_tw_xrootd_files.txt",
        "Background_dataset_files/ww_xrootd_files.txt",
        "Background_dataset_files/wz_xrootd_files.txt",
        "Background_dataset_files/zz_xrootd_files.txt",
        "Background_dataset_files/wjets_xrootd_files.txt",
        "Background_dataset_files/qcd_pt20to30_xrootd_files.txt"
    };

    const size_t MaxMuons = 2;//The data is cutted up to N muons so only 2 first muons will be slit into columns .
    const std::vector<std::string> features = getBdtFeatureNames(MaxMuons);


    
    //BDT PARAMETERS
    const unsigned int numberOfTrees = 6;
    const unsigned int maximumDepth = 50;//A depth-three tree can represent interactions among several variables.
    const double minimumNodeSizePercent = 0.001;//This controls how small a tree node is allowed to become.
    const double baggedSampleFraction = 0.05;//It can reduce correlations between trees and decrease overfitting. PVZ Only 20 % is used
    const unsigned int numberOfCuts = 30;//More cuts can improve split resolution but increase computation. TMVA evaluates a finite set of candidate positions
    const double shrinkage = 0.01;//It is the gradient boosting learning rate
    const unsigned int randomSeed = 1;
    const double decisionThreshold = 0.0;//decisionThreshold is the cutoff applied to the BDT output score to convert the continuous BDT prediction into a binary class.


    // NN  parameters adjustment
    // NOT IMPLEMENTED 3 PARTS DATA SPLITTING!!! // Starting point PRECISION:  0.860521,  DatasetUsagePercentage = 5.00, EvaluationUsagePercentage = 5.00, numberOfTrees = 5, nnBatchSize = 512; nnLearningRate = 0.001; nnDecisionThreshold = 0.5;, nnDropoutProbability = 0.00; nnHiddenLayers = {128, 64}; trainingFraction = 0.70, Epoch 5/5 training loss: 0.0204326 testing loss: 0.0216193, 26 inputs → Linear(128) → ReLU → Dropout(0) → Linear(64)  → ReLU → Dropout(0) → Linear(1)   → output logit.  lognn51
    // Reduce the  nnBatchSize to 256;  PRECISION: 0.837543  logNN52.txt
    // Increasing the epochs to 25  on nnBatchSize to 256; Very fluctuating PRECISION: 0.842328.
    // Decreased the epochs to 12  on nnBatchSize to 128; Very fluctuating PRECISION: from 0.882328 to final PRECISION: 0.853493. And so long time it took1700 s. logNN53.txt
    // Increase  nnBatchSize = 1024 and nnNumberOfEpochs = 7 PRECISION: 0.853008 so long nul less fluctuation. logNN54.txt

    //Returning to the inicial state of code of first NN.
    //Increase the nnNumberOfEpochs = 10; logNN55.txt PRECISION: 0.837543
    // Increasedd the nnBatchSize = 1024 PRECISION: 0.872498 logNN56.txt
    //Lets increase the train data from 5% to 10% and then increase the nnBatchSize = 2048 bad idea PRECISION: 0.846821 logNN57.txt
    // Lets add the nnDropoutProbability = 0.10 and return the data to 5 % and the nnBatchSize = 1024 PRECISION: 0.858802
    // Increase the nnDropoutProbability = 0.30 PRECISION: 0.855935 logNN58.txt
    // RETURN nnDropoutProbability = 0.00 and Increase the nngRate = 0.01 PRECISION: 0.846544 logNN59.txt
    // Reduce the nnLearningRate = 0.0005; PRECISION: 0.84724 logNN60.txt
    //Lets increase the epochs from 10 to nnNumberOfEpochs = 20 PRECISION: 0.856587 logNN61.txt
    // OK RETURNED BACK nnLearningRate = 0.001; AND 10 EPOCHS AND LETS INCREASE THE  nnWeightDecay = 0.001; PRECISION: 0.831601 logNN62.txt
    // Return back to back and created normal data local saving: nnNumberOfEpochs = 10, nnBatchSize = 1024, nnLearningRate = 0.001; nnWeightDecay = 0.0001; nnDropoutProbability = 0.00; nnHiddenLayers = {128, 64}; DATA/VALIDATION/EVALUATION - 25%/20%/20% PRECISION: 0.885293 logNN63.txt
    // nnNumberOfEpochs = 18; precision: 0.901264 logNN64.txt
    //nnNumberOfEpochs = 10 and increase nnWeightDecay = 0.001; but nothing special logNN65.txt
    // lets try the 3 layers nnHiddenLayers = {128, 128, 64}; not so resultative mut more stable logNN66.txt
    // nnHiddenLayers = {32, 64, 32}; precision: 0.903221 logNN67.txt
    // nnHiddenLayers = {256, 64}; precision: 0.892394 logNN68.txt
    // nnBatchSize = 512 Epoch 7/10 training loss: 0.0181285 testing loss: 0.0186336 testing precision: 0.896248 logNN68.txt
    //nnBatchSize = 256 precision: 0.885652 logNN70.txt
    //nnBatchSize = 32 nothing special testing precision: 0.853988 logNN71.txt
    //Increased testing to 100% nnHiddenLayers = {64, 64, 32};, nnNumberOfEpochs = 10; precision: 0.886307 epoch7 logNN72.txt
    // nnHiddenLayers = {128, 64, 32}; nnBatchSize = 512; precision: 0.886347 logNN73.txt
    // reduce nnLearningRate = 0.0007; nnBatchSize = 1024; and increase training data tp 50 % and validation same 20% evaluation 100% epoch7 precision: 0.889155 logNN74.txt
    // INCREASING THE AMOUNT OF DATA UP TO 4 FILES THEN PRECISION RISES TO PRECISION: 0.925144! (previous training on 2 filespersample) 
    // "MlTemp/DrellYan_NN_0889.pt" best model with  nnHiddenLayers = {128, 64, 32};, nnBatchSize = 1024;, nnNumberOfEpochs = 7;, nnWeightDecay = 0.0001;, Optimizer - Adam, Learning rate - 0.0007, Loss - Binary cross-entropy with logits
    // 26 inputs
    //   → Linear(128) → ReLU → Dropout(p=0.00)
    //   → Linear(64)  → ReLU → Dropout(p=0.00)
    //   → Linear(32)  → ReLU → Dropout(p=0.00)
    //   → Linear(1)   → logit
    //   → sigmoid      → DY probability


    // EXPERIMENTS WITH ARCHITECTURE
    // (const double DatasetUsagePercentage = 5.00; const double ValidationUsagePercentage = 20.00; const double EvaluationUsagePercentage = 10.00;)
    // L2 enabled nnWeightDecay = 0.0001;
    // logNN76 nnHiddenLayers = {64}, nnNumberOfEpochs = 10; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam
    // logNN77 nnHiddenLayers = {256}, nnNumberOfEpochs = 500; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam Precision 0.907247
    // logNN78 nnHiddenLayers = {64, 32}, nnNumberOfEpochs = 100; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam Precision 0.917973
    // logNN79 nnHiddenLayers = {256, 128}, nnNumberOfEpochs = 50; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam Precision  0.917089
    // logNN80 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 50; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam Precision 0.92133
    // logNN81 nnHiddenLayers = {128, 128, 64}, nnNumberOfEpochs = 50; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam Precision  0.923542
    // logNN82 nnHiddenLayers = {128, 128, 64, 32}, nnNumberOfEpochs = 50; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam Precision 0.907902 (long stoped)
    // logNN83 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 100; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam Precision 0.923542
    // logNN84 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 50; nnBatchSize = 1024;, Binary cross-entropy with logits, Optimizer - Adam,  nnWeightDecay = 0.001; Precision +- 0.87 laza
    // logNN85 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 50; nnWeightDecay = 0; Better results.  precision: 0.918833
    // logNN86 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 8; nnEarlyStoppingMinDelta = 0.0001; at epoch 37.
    // logNN87 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 8; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 5.0; nnNegativeClassWeight = 1.0; precision: 0.837754
    // logNN88 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 10.0; nnNegativeClassWeight = 1.0; precision: 0.797715
    // logNN89 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 0.5; precision: 0.876257
    // logNN90 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 2.0; precision: 0.94736
    // logNN91 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 3.0; precision 0.956700
    // logNN92 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 5.0; precision 0.963067
    // logNN93 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 8.0; 0.970814; Epoch 42/50
    // logNN94 nnHiddenLayers = {128, 64, 32}, nnUseEarlyStopping = true; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 12.0; precision; 0.977811 Epoch 50/50 training
    // logNN95 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 100; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 15.0; precision; 0.980434 Epoch 42/100
    // logNN96 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 100; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 18.0; precision;  0.981811    
    // logNN97 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 100; nnEarlyStoppingPatience = 10; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 21.0; precision;  0.983223
    // logNN98 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 100; nnEarlyStoppingPatience = 12; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 25.0; precision;  0.985017
    // logNN99 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 100; nnEarlyStoppingPatience = 12; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 28.0; precision;  0.986351
    // logNN100 nnHiddenLayers = {128, 64, 32}, nnNumberOfEpochs = 100; nnEarlyStoppingPatience = 12; nnEarlyStoppingMinDelta = 0.0001; nnPositiveClassWeight = 1.0; nnNegativeClassWeight = 29.0; precision; 1.0000???
    // logNN101 nnHiddenLayers = {128, 64, 32} nnPositiveClassWeight = 0.7; nnNegativeClassWeight = 29.0; DatasetUsagePercentage = 50.00; EvaluationUsagePercentage = 100.00; precision: 0.991984!!!!

    //FOCAL LOSSES IMPLEMENTED
    // logNN102 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseFocalLoss = true; nnFocalAlpha = 0.25; nnFocalGamma = 2.0;  precision: 0.954019
    // logNN103 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseFocalLoss = true; nnFocalAlpha = 0.25; nnFocalGamma = 5.0;  precision: 0.949572
    // logNN104 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseFocalLoss = true; nnFocalAlpha = 0.15; nnFocalGamma = 2.0;  precision: 0.966368
    // logNN105 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseFocalLoss = true; nnFocalAlpha = 0.05; nnFocalGamma = 2.0;  precision: 0.980586
    // logNN106 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseFocalLoss = true; nnFocalAlpha = 0.01; nnFocalGamma = 2.0;  precision: 1 and a lot of zeroes precision trainings
    // logNN107 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseWeightedBce = true; useAdamOptim = true; nnAdamBeta1 = 0.9; nnAdamBeta2 = 0.999;  precision: 0.987926
    // logNN108 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseWeightedBce = true; useAdamWWWOptim = true; nnAdamWBeta1 = 0.9; nnAdamWBeta2 = 0.999;  precision: 0.984615
    // logNN109 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseWeightedBce = true; useAdamWWWOptim = true; nnAdamWBeta1 = 0.8; nnAdamWBeta2 = 0.999;  precision: 0.982162
    // logNN110 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseWeightedBce = true; useAdamWWWOptim = true; nnAdamWBeta1 = 0.99; nnAdamWBeta2 = 0.999; precision: 0 or 0.986792
    // logNN111 nnHiddenLayers = {128, 64, 32} data 5%/10%  nnUseWeightedBce = true; useAdamWWWOptim = true; nnAdamWBeta1 = 0.95; nnAdamWBeta2 = 0.999; precision:  0.980005
    // logNN112 nnHiddenLayers = {128, 64, 32} data 5%/10%  useSGDOptim = true; nnNegativeClassWeight = 29.0; nnPositiveClassWeight = 1.0; precision: 0
    // logNN113 nnHiddenLayers = {128, 64, 32} data 5%/10%  useSGDOptim = true; nnNegativeClassWeight = 20.0; nnPositiveClassWeight = 1.0; precision: 0
    // logNN114 nnHiddenLayers = {128, 64, 32} data 5%/10%  useMomentumOptim = true; nnMomentumSGDMomentum = 0.9;  nnNegativeClassWeight = 29.0; nnPositiveClassWeight = 1.0; precision: 0.967716
    // logNN115 nnHiddenLayers = {128, 64, 32} data 5%/10%  useRMSpropOptim = true; nnRMSpropAlpha = 0.99; nnRMSpropMomentum = 0.0;  nnNegativeClassWeight = 29.0; nnPositiveClassWeight = 1.0; precision:  0.949991 - 0.987923 (Chaotic)
    // logNN116 Return back to best stable. General precision: 0.978



    //NN PARAMETERS
    const std::vector<int64_t> nnHiddenLayers = {128, 128, 64, 32};
    const unsigned int nnNumberOfEpochs = 100;
    const int64_t nnBatchSize = 1024;
    const double nnLearningRate = 0.0007;
    const double nnWeightDecay = 0;
    const double nnDropoutProbability = 0.00;
    const unsigned int nnRandomSeed = 1;
    const double nnDecisionThreshold = 0.5;


    const bool useSGDOptim = false;
    const bool useMomentumOptim = false;
    const bool useRMSpropOptim = false;
    const bool useAdamOptim = true;
    const bool useAdamWOptim = false;


    const double nnSGDMomentum = 0.0;         // Used by SGD.
    const double nnMomentumSGDMomentum = 0.9; // Used by Momentum SGD.
    const double nnRMSpropAlpha = 0.99;
    const double nnRMSpropMomentum = 0.0;
    const double nnAdamBeta1 = 0.9;           //controls how much historical gradient information is retained
    const double nnAdamBeta2 = 0.999;         //controls the decay rate of historical squared gradients
    const double nnAdamWBeta1 = 0.90;
    const double nnAdamWBeta2 = 0.999;

    const std::vector<std::string> nnComparisonModelFiles = {
        "MlTemp/NN_128_128_64_32_Adam_BS_1024.pt",
        "MlTemp/NN_128_128_64_32_RMSprop_BS_1024.pt",
        "MlTemp/NN_128_64_32_Adam_BS_1024.pt",
        "MlTemp/NN_128_64_Adam_BS_1024.pt",
        "MlTemp/NN_128_64_Adam_BS_32.pt",
        "MlTemp/NN_128_128_64_32_Adam_BS_1024_DO_03.pt"
    };

    const int nnSelectedOptimizerCount =
        static_cast<int>(useSGDOptim) + static_cast<int>(useMomentumOptim) +
        static_cast<int>(useRMSpropOptim) + static_cast<int>(useAdamOptim) +
        static_cast<int>(useAdamWOptim);
    if (nnSelectedOptimizerCount != 1)
        throw std::runtime_error("Enable exactly one NN optimizer");

    const std::string nnOptimizerName =
        useSGDOptim ? "SGD" :
        useMomentumOptim ? "Momentum" :
        useRMSpropOptim ? "RMSprop" :
        useAdamOptim ? "Adam" : "AdamW";
    
    //Saving intermediate models with high precision
    double TrainMaxAccuracy = 0.992;
    //Early Stoping
    const bool nnUseEarlyStopping = true;
    const unsigned int nnEarlyStoppingPatience = 8;
    const double nnEarlyStoppingMinDelta = 0.0001;
    //Weighted BCE
    const bool nnUseWeightedBce = true;
    const double nnPositiveClassWeight = 1.0;
    const double nnNegativeClassWeight = 1.0;
    
    // Focal-loss parameters (used only when nnUseFocalLoss is true).
    const bool nnUseFocalLoss = false;
    const double nnFocalAlpha = 0.01;
    const double nnFocalGamma = 2.0;




    // GNN PARAMETERS
    const unsigned gnnRandomSeed = 1;
    const unsigned gnnNumberOfEpochs = 10;
    const unsigned gnnEarlyStoppingPatience = 6;
    const int64_t gnnBatchSize = 512;
    const double gnnLearningRate = 0.001;
    const double gnnWeightDecay = 0.0001;
    const double gnnDropoutProbability = 0.10;
    const double gnnDecisionThreshold = 0.50;
    const double gnnEarlyStoppingMinDelta = 0.0001;

    const bool UseNeuralNetwork = true;
    const bool UseBDT = true;
    const bool UseGraphNeuralNetwork = true;

    std::string nnModelFile = "MlTemp/DrellYan_NN_" + nnOptimizerName;
    if (nnUseFocalLoss) {
        nnModelFile += "_FocalAlpha" + std::to_string(nnFocalAlpha) +
                    "_Gamma" + std::to_string(nnFocalGamma);
    } else if (nnUseWeightedBce) {
        nnModelFile += "_WeightedBCE";
    }
    nnModelFile += ".pt";


    if (UseNeuralNetwork) {
        logLine("[NN model parameters]");
        logValue("Method", "LibTorch dense neural network"); logValue("Device", "CPU");
        logValue("Optimizer", nnOptimizerName); logValue("Loss", "BCEWithLogitsLoss");
        logValue("Activation", "ReLU"); logValue("Input normalization", "Training mean and standard deviation");
        logValue("Hidden layers", nnHiddenLayers.size());
        for (size_t i = 0; i < nnHiddenLayers.size(); ++i)
            logValue("Hidden layer " + std::to_string(i + 1) + " neurons", nnHiddenLayers[i]);
        logValue("Epochs", nnNumberOfEpochs); logValue("Batch size", nnBatchSize);
        logValue("Learning rate", nnLearningRate); logValue("Weight decay", nnWeightDecay);
        logValue("Dropout probability", nnDropoutProbability); logValue("Random seed", nnRandomSeed);
        logValue("Decision threshold", nnDecisionThreshold); logValue("Model file", nnModelFile);
        logValue("Early stopping", nnUseEarlyStopping);
        logValue("Early stopping patience", nnEarlyStoppingPatience);
        logValue("Early stopping minimum validation-loss improvement", nnEarlyStoppingMinDelta);
        logValue("Positive class weight", nnPositiveClassWeight);
        logValue("Negative class weight", nnNegativeClassWeight);
        logValue("Evaluation usage [%]", EvaluationUsagePercentage);
        logValue("Loss", nnUseFocalLoss ? "Focal loss" : (nnUseWeightedBce ? "Weighted BCE" : "BCEWithLogitsLoss"));
        if (nnUseFocalLoss) {
            logValue("Focal alpha", nnFocalAlpha);
            logValue("Focal gamma", nnFocalGamma);
        }
        if (nnUseWeightedBce) {
            logValue("Positive class weight", nnPositiveClassWeight);
            logValue("Negative class weight", nnNegativeClassWeight);
        }
    } else {
        logLine("[BDT model parameters]");
        logValue("Method", "BDTG"); logValue("Boost type", "Gradient"); logValue("Number of trees", numberOfTrees);
        logValue("Maximum depth", maximumDepth); logValue("Minimum node size [%]", minimumNodeSizePercent);
        logValue("Bagged sample fraction", baggedSampleFraction); logValue("Number of cuts", numberOfCuts);
        logValue("Shrinkage", shrinkage); logValue("Random seed", randomSeed); logValue("Decision threshold", decisionThreshold);
    }

    
    const bool PrepareLocalData = false ; // Set true once to rebuild the local MC files.
    const bool UseSMOTE = false;
    const size_t SmoteKNeighbors = 5;
    const double SmoteTargetRatio = 1.0; // Target IsDyProcess=true / background ratio.
    const unsigned SmoteRandomSeed = 1;

    const std::string localDir = "MlTemp/PreparedDY";
    auto percentTag = [](double value) {
        std::ostringstream text;
        text << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
        std::string tag = text.str();
        std::replace(tag.begin(), tag.end(), '.', 'p');
        return tag;
    };

    const std::string baseSettings =
        std::to_string(DevelopmentFilesPerSample) + "files_D" +
        percentTag(DatasetUsagePercentage) + "pct_V" +
        percentTag(ValidationUsagePercentage) + "pct_E" +
        percentTag(EvaluationUsagePercentage) + "pct";
    const std::string smoteTag = UseSMOTE
        ? "_smote_k" + std::to_string(SmoteKNeighbors) +
        "_ratio" + percentTag(SmoteTargetRatio) +
        "_seed" + std::to_string(SmoteRandomSeed)
        : "";
    const std::string settings = baseSettings + smoteTag;

    const std::string trainFile = localDir + "/DY_train_" + settings + ".root";
    const std::string rawTrainFile = UseSMOTE ? localDir + "/DY_train_" + settings + "_preSmote.root" : trainFile;
    const std::string validationFile = localDir + "/DY_validation_" + settings + ".root";
    const std::string evaluationFile = localDir + "/DY_test_" + settings + ".root";

    const std::string graphDir = "MlTemp/GraphDY_Integrated";
    const std::string graphTrainFile = graphDir + "/DY_train_" + settings + "_graphs.root";
    const std::string graphValidationFile = graphDir + "/DY_validation_" + settings + "_graphs.root";
    const std::string graphTestFile = graphDir + "/DY_test_" + settings + "_graphs.root";
    const std::string graphModelFile =
        "MlTemp/GNN/DrellYan_GCN_" + settings +
        "_E" + std::to_string(gnnNumberOfEpochs) +
        "_B" + std::to_string(gnnBatchSize) +
        "_LR" + percentTag(gnnLearningRate) +
        "_DO" + percentTag(gnnDropoutProbability) +
        "_S" + std::to_string(gnnRandomSeed) + ".pt";

    if (UseGraphNeuralNetwork) {
        logLine("[Graph GNN model parameters]");
        logValue("Method", "Graph convolutional neural network");
        logValue("Device", "CPU");
        logValue("Graph convolution layers", "2 x 64");
        logValue("Connected layers", "64, 32, 1");
        logValue("Optimizer", "Adam");
        logValue("Loss", "BCEWithLogitsLoss");
        logValue("Input normalization", "Training graph node and global means and scales");
        logValue("Epochs", gnnNumberOfEpochs);
        logValue("Early stopping patience", gnnEarlyStoppingPatience);
        logValue("Batch size", gnnBatchSize);
        logValue("Learning rate", gnnLearningRate);
        logValue("Weight decay", gnnWeightDecay);
        logValue("Dropout probability", gnnDropoutProbability);
        logValue("Random seed", gnnRandomSeed);
        logValue("Decision threshold", gnnDecisionThreshold);
        logValue("Model file", graphModelFile);
        logValue("Training graph file", graphTrainFile);
        logValue("Validation graph file", graphValidationFile);
        logValue("Test graph file", graphTestFile);
    }


    const std::vector<double> crossSectionsPb = {
        5396.0, 687.1, 32.45, 32.51, 75.88, 27.56, 12.08, 54110.0, 2.529e6
    }; // DY, ttbar, top-tW, antitop-tW, WW, WZ, ZZ, W+jets, QCD.

    const bool CreateMcRealDataFractionPlots = false;

    if (!PrepareLocalData) {
        ROOT::DisableImplicitMT();

        
        std::vector<double> sumGenWeights(crossSectionsPb.size());
        const std::vector<std::string> savedFiles = {trainFile, validationFile, evaluationFile};

        for (size_t fileIndex = 0; fileIndex < savedFiles.size(); ++fileIndex) {
            std::unique_ptr<TFile> metadata(TFile::Open(savedFiles[fileIndex].c_str(), "READ"));
            if (!metadata || metadata->IsZombie())
                throw std::runtime_error("Missing local MC file: " + savedFiles[fileIndex] +
                                         "; run with PrepareLocalData = true");

            auto readInt = [&](const std::string& key) {
                auto* value = dynamic_cast<TParameter<int>*>(metadata->Get(key.c_str()));
                if (!value) throw std::runtime_error("Missing " + key + " in " + savedFiles[fileIndex]);
                return value->GetVal();
            };
            auto readDouble = [&](const std::string& key) {
                auto* value = dynamic_cast<TParameter<double>*>(metadata->Get(key.c_str()));
                if (!value) throw std::runtime_error("Missing " + key + " in " + savedFiles[fileIndex]);
                return value->GetVal();
            };
            auto checkDouble = [&](const std::string& key, double expected) {
                if (std::abs(readDouble(key) - expected) > 1e-9)
                    throw std::runtime_error("Prepared data setting changed: " + key +
                                             "; run with PrepareLocalData = true");
            };

            if (readInt("PreparedSchemaVersion") != (UseSMOTE ? 2 : 1) ||
                readInt("DevelopmentMode") != static_cast<int>(DevelopmentMode) ||
                readInt("DevelopmentFilesPerSample") != static_cast<int>(DevelopmentFilesPerSample) ||
                readInt("MaxMuons") != static_cast<int>(MaxMuons) ||
                readInt("SplitSeed") != static_cast<int>(randomSeed))
                throw std::runtime_error("Prepared data settings changed; run with PrepareLocalData = true");

            if (UseSMOTE) {
                if (readInt("SmoteEnabled") != 1 ||
                    readInt("SmoteKNeighbors") != static_cast<int>(SmoteKNeighbors) ||
                    readInt("SmoteRandomSeed") != static_cast<int>(SmoteRandomSeed))
                    throw std::runtime_error("Prepared SMOTE settings changed; run with PrepareLocalData = true");
                checkDouble("SmoteTargetRatio", SmoteTargetRatio);
            }
            
                    
            checkDouble("TrainingFraction", trainingFraction);
            checkDouble("DatasetUsagePercentage", DatasetUsagePercentage);
            checkDouble("ValidationUsagePercentage", ValidationUsagePercentage);
            checkDouble("EvaluationUsagePercentage", EvaluationUsagePercentage);

            for (size_t i = 0; i < sumGenWeights.size(); ++i) {
                const double value = readDouble("McSumGenWeight_" + std::to_string(i));
                if (!std::isfinite(value) || value == 0.0)
                    throw std::runtime_error("Invalid saved MC generator-weight sum");
                if (fileIndex != 0 && value != sumGenWeights[i])
                    throw std::runtime_error("Local MC files have inconsistent metadata");
                sumGenWeights[i] = value;
            }
        }

        ROOT::RDataFrame train("Events", trainFile);
        ROOT::RDataFrame validation("Events", validationFile);
        ROOT::RDataFrame evaluation("Events", evaluationFile);

        std::string nnModel, bdtModel;
        // if (UseNeuralNetwork) {
        //     nnModel = trainDrellYanNn(
        //         features, train, validation, nnModelFile, nnHiddenLayers,
        //         nnNumberOfEpochs, nnBatchSize, nnLearningRate, nnWeightDecay,
        //         useSGDOptim, useMomentumOptim, useRMSpropOptim, useAdamOptim, useAdamWOptim,
        //         nnSGDMomentum, nnMomentumSGDMomentum, nnRMSpropAlpha, nnRMSpropMomentum,
        //         nnAdamBeta1, nnAdamBeta2, nnAdamWBeta1, nnAdamWBeta2,
        //         nnDropoutProbability, nnRandomSeed, 100.0, numberOfThreads,
        //         nnDecisionThreshold, TrainMaxAccuracy , nnUseEarlyStopping,
        //         nnEarlyStoppingPatience, nnEarlyStoppingMinDelta,
        //         nnUseWeightedBce, nnPositiveClassWeight, nnNegativeClassWeight,
        //         nnUseFocalLoss, nnFocalAlpha, nnFocalGamma);
        //     logValue("Trained NN model", nnModel);
        // }
        
        // if (UseBDT) {
        //     bdtModel = trainDrellYanBdt(
        //         features, train, validation,
        //         "MlTemp/TMVA_DY_training.root", "MlTemp/BDT_training_history.root",
        //         "DrellYanClassification.weights.xml", "BDTG", "DY_BDT_dataset",
        //         numberOfTrees, maximumDepth, minimumNodeSizePercent,
        //         baggedSampleFraction, numberOfCuts, shrinkage, randomSeed,
        //         100.0, numberOfThreads);
        //     logValue("Trained BDT model", bdtModel);
        // }

        // std::string gnnModel;
        // if (UseGraphNeuralNetwork) {
        //     gnnModel = trainDrellYanGnn(
        //         graphTrainFile, graphValidationFile, graphModelFile,
        //         gnnRandomSeed, gnnNumberOfEpochs, gnnEarlyStoppingPatience,
        //         gnnBatchSize, gnnLearningRate, gnnWeightDecay,
        //         gnnDropoutProbability, gnnDecisionThreshold,
        //         gnnEarlyStoppingMinDelta, numberOfThreads);
        // }

        


        // Shared remote real-data loading and feature preparation for both models.
        const auto realFiles = loadFileList(
            RealDataFilesPath, DevelopmentMode, DevelopmentRealDataFiles);
        const double luminosityFb = calculateIntegratedLuminosityFb(
            realFiles, JsonLuminosityPath, LuminosityCsvPath);

        std::vector<double> mcScales;
        mcScales.reserve(crossSectionsPb.size());
        for (size_t i = 0; i < crossSectionsPb.size(); ++i)
            mcScales.push_back(crossSectionsPb[i] * luminosityFb * 1000.0 /
                               sumGenWeights[i]);

        ROOT::RDataFrame realData("Events", realFiles);
        auto realWithIndex = realData
            .DefinePerSample("SourceFileId",
                [realFiles](unsigned int, const ROOT::RDF::RSampleInfo& info) -> UInt_t {
                    for (UInt_t i = 0; i < realFiles.size(); ++i)
                        if (info.Contains(realFiles[i])) return i;
                    throw std::runtime_error("Cannot determine real-data source file");
                })
            .Define("Index",
                [](UInt_t fileId, UInt_t run, UInt_t lumi, ULong64_t event) {
                    return makeEventIndex(fileId, run, lumi, event);
                }, {"SourceFileId", "run", "luminosityBlock", "event"});

        auto realForTesting = realWithIndex.Filter(
            [trainingFraction](ULong64_t index) {
                return !(static_cast<double>(index % 100) / 100.0 < trainingFraction);
            }, {"Index"});
        auto filteredReal = HLT_IsoMu24_pT_n_filter(
            filterLuminosity(realForTesting, JsonLuminosityPath));
        auto realFeatures = NormalizeToBdtDataFrame(filteredReal, MaxMuons);
        if (realFeatures.features != features)
            throw std::runtime_error("Real-data and MC feature lists differ");


        PredictionResult nnPrediction, bdtPrediction, gnnPrediction;
        if (UseNeuralNetwork) {
            nnPrediction = evaluateDrellYanNn(
                features,
                evaluation,
                realFeatures.df,
                // nnModel,
                "MlTemp/NN_128_128_64_32_Adam_BS_1024_DO_03.pt",
                nnDecisionThreshold,
                EvaluationUsagePercentage,
                HistogramUsagePercentage,
                FalseHistogramUsagePercentage,
                randomSeed,
                nnBatchSize,
                numberOfThreads,
                BackgroundFilesPaths,
                mcScales,
                nnComparisonModelFiles);
        }
        if (UseBDT) {
            bdtPrediction = evaluateDrellYanBdt(
                features,
                evaluation,
                realFeatures.df,
                // bdtModel,
                "MlTemp/DY_BDT_dataset/weights/DrellYanClassification.weights.xml_BDTG.weights.xml",
                "BDTG",
                decisionThreshold,
                EvaluationUsagePercentage,
                HistogramUsagePercentage,
                FalseHistogramUsagePercentage,
                randomSeed,
                BackgroundFilesPaths,
                mcScales);
        }

        if (UseGraphNeuralNetwork) {
            gnnPrediction = evaluateDrellYanGnn(
                graphTestFile,
                // gnnModel,
                "MlTemp/GNN/DrellYan_GCN_4files_D50pct_V20pct_E100pct_E10_B512_LR0p001_BEST_BIG_DATA.pt",
                gnnDecisionThreshold,
                gnnDropoutProbability,
                numberOfThreads);
        }

        if (UseNeuralNetwork && UseBDT && !UseGraphNeuralNetwork) {
            const ULong64_t histogramKeep =
                static_cast<ULong64_t>(std::llround(HistogramUsagePercentage * 100.0));
            const ULong64_t evaluationKeep =
                static_cast<ULong64_t>(std::llround(EvaluationUsagePercentage * 100.0));

            auto commonHistogramDf = evaluation
                .Filter([evaluationKeep, randomSeed](ULong64_t index) {
                    return mix64(index ^ static_cast<ULong64_t>(randomSeed) ^
                                 0xd1b54a32d192ed03ULL) % 10000ULL < evaluationKeep;
                }, {"Index"})
                .Filter([histogramKeep, randomSeed](ULong64_t index) {
                    return (index * 3571ULL + randomSeed) % 10000ULL < histogramKeep;
                }, {"Index"});

            ModelsEvaluation(commonHistogramDf, nnPrediction, bdtPrediction,
                             nnModel, bdtModel, BackgroundFilesPaths);
        }

        if (UseNeuralNetwork && UseBDT && UseGraphNeuralNetwork) {
            const ULong64_t histogramKeep =
                static_cast<ULong64_t>(std::llround(HistogramUsagePercentage * 100.0));
            const ULong64_t evaluationKeep =
                static_cast<ULong64_t>(std::llround(EvaluationUsagePercentage * 100.0));

            auto commonHistogramDf = evaluation
                .Filter([evaluationKeep, randomSeed](ULong64_t index) {
                    return mix64(index ^ static_cast<ULong64_t>(randomSeed) ^
                                 0xd1b54a32d192ed03ULL) % 10000ULL < evaluationKeep;
                }, {"Index"})
                .Filter([histogramKeep, randomSeed](ULong64_t index) {
                    return (index * 3571ULL + randomSeed) % 10000ULL < histogramKeep;
                }, {"Index"});

            ModelsEvaluationGnnNnBdt(commonHistogramDf, gnnPrediction, nnPrediction, bdtPrediction);
        }
        
        logElapsedTime("MlRun complete");
        return;
    }
    
    logLine("--- CREATE TRAINING AND TESTING DATA ---");

    const auto dyMainFiles = loadFileList(DyMainFilesPath, DevelopmentMode, DevelopmentFilesPerSample);

    std::vector<std::string> allFiles = dyMainFiles;
    std::vector<UInt_t> allFileClasses(dyMainFiles.size(), 1);
    std::vector<std::vector<std::string>> mcFilesBySource{dyMainFiles};

    for (size_t i = 0; i < BackgroundFilesPaths.size(); ++i) {
        const auto files = loadFileList(BackgroundFilesPaths[i], DevelopmentMode, DevelopmentFilesPerSample);
        mcFilesBySource.push_back(files);
        allFiles.insert(allFiles.end(), files.begin(), files.end());
        allFileClasses.insert(allFileClasses.end(), files.size(), static_cast<UInt_t>(i + 2));
    }

    ROOT::EnableImplicitMT(numberOfThreads);
    ROOT::RDataFrame dfMainAndBg("Events", allFiles);

    auto dfMarkedEvents = dfMainAndBg
        .DefinePerSample("SourceFileId",
            [allFiles](unsigned int, const ROOT::RDF::RSampleInfo& info) -> UInt_t {
                for (UInt_t i = 0; i < allFiles.size(); ++i)
                    if (info.Contains(allFiles[i])) return i;
                throw std::runtime_error("Cannot determine source file");
            })
        .Define("FILE_CLASSIFICATOR",
            [allFileClasses](UInt_t fileId) { return allFileClasses.at(fileId); },
            {"SourceFileId"});

    auto dfWithIndex = dfMarkedEvents.Define(
        "Index",
        [](UInt_t fileId, UInt_t run, UInt_t lumi, ULong64_t event) {
            return makeEventIndex(fileId, run, lumi, event);
        },
        {"SourceFileId", "run", "luminosityBlock", "event"});

    auto dfWithKey = dfWithIndex.Define(
        "EventKeyParts",
        [](UInt_t fileId, UInt_t run, UInt_t lumi, ULong64_t event) {
            return ROOT::VecOps::RVec<ULong64_t>{
                static_cast<ULong64_t>(fileId),
                static_cast<ULong64_t>(run),
                static_cast<ULong64_t>(lumi),
                event
            };
        },
        {"SourceFileId", "run", "luminosityBlock", "event"}
    );

    auto filteredMcEvents = HLT_IsoMu24_pT_n_filter(dfWithKey);

    auto labeledMcDf = filteredMcEvents
        .Define("IsDyProcess",
            [](UInt_t fileClass) { return fileClass == 1; },
            {"FILE_CLASSIFICATOR"});

    auto bdtData = NormalizeToBdtDataFrame(labeledMcDf, MaxMuons);


    std::cout << "\n--- BDT DATA NORMALIZATION ---\n";
    std::cout << "Max muons per event: " << MaxMuons << '\n';
    std::cout << "Input columns: " << labeledMcDf.GetColumnNames().size() << '\n';
    std::cout << "Normalized columns: " << bdtData.df.GetColumnNames().size() << '\n';
    std::cout << "BDT scalar features: " << features.size() << '\n';

    for (const auto& feature : features)
        std::cout << "  " << feature << " [" << bdtData.df.GetColumnType(feature) << "]\n";

    std::cout << "Normalization completed\n";

    auto dfWithSplit = bdtData.df.Define("IsTraining",
        [trainingFraction](ULong64_t index) {
            return static_cast<double>(index % 100) / 100.0 < trainingFraction;
        }, {"Index"});


    // std::vector<std::string> cachedColumns = features;

    // cachedColumns.emplace_back("Index");
    // cachedColumns.emplace_back("IsDyProcess");
    // cachedColumns.emplace_back("IsTraining");

    // auto cachedBdtData = dfWithSplit.Cache(cachedColumns);

    ROOT::RDF::RNode trainingNode = dfWithSplit.Filter("IsTraining");  // 70%
    ROOT::RDF::RNode testingNode = dfWithSplit.Filter("!IsTraining");  // 30%

    if (PrepareLocalData) {
        if (ValidationUsagePercentage <= 0.0 || ValidationUsagePercentage >= 100.0)
            throw std::runtime_error("Validation percentage must be between 0 and 100");

        gSystem->mkdir(localDir.c_str(), true);
        const auto trainKeep = static_cast<ULong64_t>(std::llround(DatasetUsagePercentage * 100.0));
        const auto validationKeep = static_cast<ULong64_t>(std::llround(ValidationUsagePercentage * 100.0));

        const auto selectTrain = [trainKeep, randomSeed](ULong64_t index) {
            return (index * 7919ULL + randomSeed) % 10000ULL < trainKeep;
        };
        const auto selectValidation = [validationKeep, randomSeed](ULong64_t index) {
            return mix64(index ^ static_cast<ULong64_t>(randomSeed) ^
                         0x243f6a8885a308d3ULL) % 10000ULL < validationKeep;
        };

        std::vector<std::string> columns = features;
        for (const char* name : {"Muon_pt", "Muon_eta", "Muon_phi"})
            if (std::find(columns.begin(), columns.end(), name) == columns.end())
                columns.emplace_back(name);
        columns.push_back("Index");
        columns.push_back("IsDyProcess");
        columns.push_back("FILE_CLASSIFICATOR");
        columns.push_back("HLT_IsoMu24");
        columns.push_back("genWeight");

        ROOT::RDF::RSnapshotOptions options;
        options.fLazy = true;
        options.fCompressionAlgorithm = ROOT::RCompressionSetting::EAlgorithm::kLZ4;
        options.fCompressionLevel = 4;

        auto selectedTraining = trainingNode.Filter(selectTrain, {"Index"});
        auto savedTrain = selectedTraining
            .Filter([selectValidation](ULong64_t index) { return !selectValidation(index); }, {"Index"})
            .Snapshot("Events", rawTrainFile, columns, options);
        auto savedValidation = selectedTraining.Filter(selectValidation, {"Index"})
            .Snapshot("Events", validationFile, columns, options);
        auto savedEvaluation = testingNode.Snapshot("Events", evaluationFile, columns, options);

        ROOT::RDF::RunGraphs(std::vector<ROOT::RDF::RResultHandle>{
            savedTrain, savedValidation, savedEvaluation
        });

        if (UseSMOTE) {
            ROOT::RDataFrame originalTrain("Events", rawTrainFile);
            CreateSmoteTrainingFile(originalTrain, features, trainFile,
                                    SmoteKNeighbors, SmoteTargetRatio, SmoteRandomSeed);
        }

        if (mcFilesBySource.size() != crossSectionsPb.size())
            throw std::runtime_error("MC source and cross-section counts differ");

        std::vector<double> sumGenWeights;
        sumGenWeights.reserve(mcFilesBySource.size());
        for (const auto& sourceFiles : mcFilesBySource) {
            ROOT::RDataFrame runs("Runs", sourceFiles);
            const double sum = *runs.Sum<double>("genEventSumw");
            if (!std::isfinite(sum) || sum == 0.0)
                throw std::runtime_error("Invalid MC generator-weight sum");
            sumGenWeights.push_back(sum);
        }

        for (const auto& path : {trainFile, validationFile, evaluationFile}) {
            std::unique_ptr<TFile> metadata(TFile::Open(path.c_str(), "UPDATE"));
            if (!metadata || metadata->IsZombie())
                throw std::runtime_error("Cannot write prepared-data metadata: " + path);

            metadata->cd();
            TParameter<int>("PreparedSchemaVersion", UseSMOTE ? 2 : 1).Write();
            if (UseSMOTE) {
                TParameter<int>("SmoteEnabled", 1).Write();
                TParameter<int>("SmoteKNeighbors", static_cast<int>(SmoteKNeighbors)).Write();
                TParameter<double>("SmoteTargetRatio", SmoteTargetRatio).Write();
                TParameter<int>("SmoteRandomSeed", static_cast<int>(SmoteRandomSeed)).Write();
            }
            TParameter<int>("DevelopmentMode", static_cast<int>(DevelopmentMode)).Write();
            TParameter<int>("DevelopmentFilesPerSample",
                            static_cast<int>(DevelopmentFilesPerSample)).Write();
            TParameter<int>("MaxMuons", static_cast<int>(MaxMuons)).Write();
            TParameter<int>("SplitSeed", static_cast<int>(randomSeed)).Write();
            TParameter<double>("TrainingFraction", trainingFraction).Write();
            TParameter<double>("DatasetUsagePercentage", DatasetUsagePercentage).Write();
            TParameter<double>("ValidationUsagePercentage", ValidationUsagePercentage).Write();
            TParameter<double>("EvaluationUsagePercentage", EvaluationUsagePercentage).Write();
            for (size_t i = 0; i < sumGenWeights.size(); ++i) {
                const std::string key = "McSumGenWeight_" + std::to_string(i);
                TParameter<double>(key.c_str(), sumGenWeights[i]).Write();
            }
        }

        SaveGraphFiles(selectedTraining, testingNode, graphTrainFile, graphValidationFile, graphTestFile, selectValidation);

        PrintTreeEntryCounts("Local prepared event counts:", "Events", {trainFile, validationFile, evaluationFile});

        logElapsedTime("Local NN datasets saved");
        return;
    }

    logElapsedTime("MlRun complete");
}

