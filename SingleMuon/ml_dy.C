
#ifndef ML_DY_C
#define ML_DY_C

#include <ROOT/RDataFrame.hxx>
#include <TMVA/Config.h>
#include <TMVA/DataLoader.h>
#include <TMVA/Factory.h>
#include <TMVA/Reader.h>
#include <TMVA/Tools.h>
#include <TMVA/Types.h>
#include <TMVA/DecisionTree.h>
#include <TMVA/Event.h>
#include <TMVA/MethodBDT.h>
#include <TCut.h>
#include <TFile.h>
#include <TRandom.h>
#include <TTree.h>
#include <TCanvas.h>
#include <TGraph.h>
#include <TLegend.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <ROOT/RVec.hxx>
#include <Math/Vector4D.h>
#include <TH1D.h>
#include <TSystem.h>
#include <unordered_set>
#include <random>
// #include <torch/torch.h>
#include <torch/types.h>                           // Tensors, tensor creation and operations
#include <torch/utils.h>                           // manual_seed and NoGradGuard
#include <torch/nn/module.h>                       // Base neural-network module
#include <torch/nn/pimpl.h>                        // TORCH_MODULE
#include <torch/nn/modules/container/sequential.h> // Sequential network
#include <torch/nn/modules/linear.h>               // Linear layers
#include <torch/nn/modules/activation.h>           // ReLU
#include <torch/nn/modules/dropout.h>              // Dropout
#include <torch/nn/functional/loss.h>              // Binary cross-entropy with logits
#include <torch/optim/adam.h>                      // Adam optimizer
#include <torch/optim/sgd.h>
#include <torch/optim/rmsprop.h>
#include <torch/optim/adamw.h>
#include <torch/serialize/archive.h>
#include <array>
#include <unordered_map>
// Graph
#include <TParameter.h>
#include <TTreeReader.h>
#include <TTreeReaderArray.h>
#include <TTreeReaderValue.h>
#include <filesystem>
#include <numeric>


// Functions implemented in ML.C, after #include "ml_dy.C".
ULong64_t mix64(ULong64_t x);
ROOT::RDF::RNode HLT_IsoMu24_pT_n_filter(ROOT::RDF::RNode df);
ROOT::RDF::RNode makeMuonAndDimuonKinematicsDataFrame(ROOT::RDF::RNode df);

struct BdtHistory {
    std::vector<double> accuracy;
    std::vector<double> loss;
    std::vector<double> precision;
};

BdtHistory calculateBdtHistory(TMVA::MethodBDT& bdt, TMVA::Types::ETreeType dataType)
{
    const auto& forest = bdt.GetForest();
    const auto& events = bdt.GetEventCollection(dataType);
    const size_t nTrees = forest.size();
    BdtHistory result{std::vector<double>(nTrees, 0.0), std::vector<double>(nTrees, 0.0), std::vector<double>(nTrees, 0.0)};
    std::vector<double> correct(nTrees, 0.0), losses(nTrees, 0.0), total(nTrees, 0.0), truePositive(nTrees, 0.0), falsePositive(nTrees, 0.0);

    for (const TMVA::Event* event : events) {
        const bool signal = bdt.DataInfo().IsSignal(event);
        double score = 0.0;
        for (size_t tree = 0; tree < nTrees; ++tree) {
            score += forest[tree]->CheckEvent(event, false);
            const bool predictedSignal = score >= 0.0;
            const double probability = std::clamp(1.0 / (1.0 + std::exp(-2.0 * score)), 1e-15, 1.0 - 1e-15);
            total[tree] += 1.0;
            if (predictedSignal == signal) correct[tree] += 1.0;
            if (predictedSignal) { if (signal) truePositive[tree] += 1.0; else falsePositive[tree] += 1.0; }
            losses[tree] += signal ? -std::log(probability) : -std::log(1.0 - probability);
        }
    }

    for (size_t tree = 0; tree < nTrees; ++tree) {
        if (total[tree] > 0.0) { result.accuracy[tree] = correct[tree] / total[tree]; result.loss[tree] = losses[tree] / total[tree]; }
        const double selected = truePositive[tree] + falsePositive[tree];
        if (selected > 0.0) result.precision[tree] = truePositive[tree] / selected;
    }
    return result;
}


void saveBdtHistory(TMVA::MethodBDT& bdt, const std::string& fileName)
{
    const auto h = calculateBdtHistory(bdt, TMVA::Types::kTesting);

    TFile file(fileName.c_str(), "RECREATE");
    gSystem->mkdir("Images", true);

    auto save = [&](const char* name, const char* title, const std::vector<double>& y) {
        TGraph graph(y.size());

        for (size_t i = 0; i < y.size(); ++i)
            graph.SetPoint(i, i + 1, y[i]);

        graph.SetName(name);
        graph.SetTitle(title);
        graph.SetLineWidth(2);
        graph.Write();

        TCanvas canvas(("c_" + std::string(name)).c_str(), "", 900, 650);
        graph.Draw("AL");
        canvas.SaveAs(("Images/" + std::string(name) + ".png").c_str());
    };

    save("precision", "Precision vs number of trees;Trees;Precision", h.precision);
    save("accuracy",  "Accuracy vs number of trees;Trees;Accuracy", h.accuracy);
    save("loss",      "Log-loss vs number of trees;Trees;Loss", h.loss);

    file.Write();
}

std::string trainDrellYanBdt(
    const std::vector<std::string>& features,
    ROOT::RDF::RNode trainingDf,
    ROOT::RDF::RNode testingDf,
    const std::string& tmvaOutputFile,
    const std::string& historyRootFile,
    const std::string& factoryName,
    const std::string& methodName,
    const std::string& datasetName,
    unsigned numberOfTrees,
    unsigned maximumDepth,
    double minimumNodeSizePercent,
    double baggedSampleFraction,
    unsigned numberOfCuts,
    double shrinkage,
    unsigned randomSeed,
    double datasetUsagePercentage,
    unsigned numberOfThreads)
{
    std::cout << "trainDrellYanBdt start\n";
    std::cout << "Features: " << features.size() << "\n";
    std::cout << "Dataset usage: " << datasetUsagePercentage << "%\n";
    std::cout << "Dataset: " << datasetName << ", Factory: " << factoryName << ", Method: " << methodName << "\n";

    if (datasetUsagePercentage <= 0.0 || datasetUsagePercentage > 100.0)
        throw std::runtime_error("Dataset usage percentage must be in (0, 100]");

    const ULong64_t keepThreshold = static_cast<ULong64_t>(std::llround(datasetUsagePercentage * 100.0));

    std::cout << "Dataset keep threshold: " << keepThreshold << "/10000\n";

    const auto useEvent = [keepThreshold, randomSeed](ULong64_t index) {
        return (index * 7919ULL + randomSeed) % 10000ULL < keepThreshold;
    };

    std::cout << "Applying dataset percentage filter to training and testing dataframes\n";
    auto trainingUsed = trainingDf.Filter(useEvent, {"Index"});
    auto testingUsed = testingDf.Filter(useEvent, {"Index"});

    std::cout << "Initializing TMVA\n";
    TMVA::Tools::Instance();//Initialize TMVA and define the input features

    TMVA::gConfig().GetIONames().fWeightFileDirPrefix = "MlTemp";//Then locations for the generated model weights are configured
    TMVA::gConfig().GetIONames().fWeightFileDir = "weights";

    std::cout << "Creating TMVA DataLoader: " << datasetName << "\n";
    TMVA::DataLoader loader(datasetName.c_str());//DataLoader is essentially TMVA's container. Holds features, signal training events, background training events, signal testing events, background testing events
    //The testing events are loaded into TMVA::DataLoader mainly so that you can evaluate the trained model on unseen data afterward

    std::cout << "Registering TMVA input features\n";
    for (const std::string& feature : features)
        loader.AddVariable(feature.c_str(), 'F');//Feature registration, 'F' means floating-point variable.

    std::cout << "Checking that all requested features exist\n";
    for (const auto& feature : features) {
        if (!trainingUsed.HasColumn(feature))
            throw std::runtime_error("Missing training feature: " + feature);
        if (!testingUsed.HasColumn(feature))
            throw std::runtime_error("Missing testing feature: " + feature);
    }

    logLine("");
    logLine("--- BDT TRAINING FEATURES ---");
    logValue("Number of features", features.size());

    for (size_t i = 0; i < features.size(); ++i)
        logValue("Feature " + std::to_string(i + 1), features[i]);

    if (!trainingUsed.HasColumn("IsDyProcess") ||
        !testingUsed.HasColumn("IsDyProcess"))
        throw std::runtime_error("Missing IsDyProcess column");

    std::cout << "IsDyProcess label column exists\n";
    std::cout << "Creating lazy Take actions for feature columns\n";

    std::vector<ROOT::RDF::RResultPtr<std::vector<Float_t>>> trainingColumns;
    std::vector<ROOT::RDF::RResultPtr<std::vector<Float_t>>> testingColumns;
    trainingColumns.reserve(features.size());
    testingColumns.reserve(features.size());

    for (const auto& feature : features) {
        trainingColumns.emplace_back(trainingUsed.Take<Float_t>(feature));
        testingColumns.emplace_back(testingUsed.Take<Float_t>(feature));
    }

    std::cout << "Creating lazy Take actions for labels\n";
    auto trainingLabels = trainingUsed.Take<bool>("IsDyProcess");
    auto testingLabels = testingUsed.Take<bool>("IsDyProcess");

    std::vector<ROOT::RDF::RResultHandle> handles;
    handles.reserve(features.size() * 2 + 2);

    for (auto& column : trainingColumns)
        handles.emplace_back(column);
    for (auto& column : testingColumns)
        handles.emplace_back(column);

    handles.emplace_back(trainingLabels);
    handles.emplace_back(testingLabels);

    std::cout << "Prepared " << handles.size() << " RDataFrame lazy actions\n";
    std::cout << "Executing training/testing RDataFrame graphs\n";

    logElapsedTime("lazy RDataFrame computations START");
    ROOT::RDF::RunGraphs(handles);//ROOT to execute several lazy RDataFrame computations together
    logElapsedTime("lazy RDataFrame computations END");

    std::cout << "RDataFrame graphs completed\n";
    std::cout << "Training rows after dataset percentage filter: " << trainingLabels->size() << "\n";
    std::cout << "Testing rows after dataset percentage filter: " << testingLabels->size() << "\n";

    ULong64_t trainingSignal = 0;
    ULong64_t trainingBackground = 0;
    ULong64_t testingSignal = 0;
    ULong64_t testingBackground = 0;

    std::cout << "Preparing function for transferring events into TMVA DataLoader\n";

    auto addEventsToTmva = [&](auto& columns,
                               auto& labels,
                               bool training) {
        std::cout << "Adding " << (training ? "training" : "testing")
                  << " events to TMVA, input rows: " << labels->size() << "\n";

        std::vector<Double_t> eventValues(features.size());

        for (size_t entry = 0; entry < labels->size(); ++entry) {
            bool valid = true;

            for (size_t i = 0; i < features.size(); ++i) {
                const Float_t value = columns[i]->at(entry);

                if (!std::isfinite(value)) {
                    valid = false;
                    break;
                }

                eventValues[i] = value;
            }

            if (!valid)
                continue;

            const bool isDyProcess = labels->at(entry);

            if (training && isDyProcess) {
                loader.AddSignalTrainingEvent(eventValues, 1.0);
                ++trainingSignal;
            } else if (training) {
                loader.AddBackgroundTrainingEvent(eventValues, 1.0);
                ++trainingBackground;
            } else if (isDyProcess) {
                loader.AddSignalTestEvent(eventValues, 1.0);
                ++testingSignal;
            } else {
                loader.AddBackgroundTestEvent(eventValues, 1.0);
                ++testingBackground;
            }
        }

        std::cout << "Finished adding " << (training ? "training" : "testing") << " events to TMVA\n";
    };

    logElapsedTime("addEventsToTmva START");

    std::cout << "Transferring training events to TMVA\n";
    addEventsToTmva(trainingColumns, trainingLabels, true);

    std::cout << "Transferring testing events to TMVA\n";
    addEventsToTmva(testingColumns, testingLabels, false);

    logElapsedTime("addEventsToTmva END");

    const ULong64_t totalTrainingEvents = trainingSignal + trainingBackground;

    std::cout << "TMVA event loading completed\n";
    std::cout << "Training signal: " << trainingSignal << "\n";
    std::cout << "Training background: " << trainingBackground << "\n";
    std::cout << "Testing signal: " << testingSignal << "\n";
    std::cout << "Testing background: " << testingBackground << "\n";

    logValue("Training events total", totalTrainingEvents);
    logLine("");
    logLine("--- BDT TRAINING DATA ---");
    logValue("Dataset usage (%)", datasetUsagePercentage);
    logValue("Training signal", trainingSignal);
    logValue("Training background", trainingBackground);
    logValue("Testing signal", testingSignal);
    logValue("Testing background", testingBackground);

    //Calculate the baseline accuracy
    const double trainingBaselineAccuracy =
        static_cast<double>(trainingBackground) /
        static_cast<double>(trainingSignal + trainingBackground);

    const double testingBaselineAccuracy =
        static_cast<double>(testingBackground) /
        static_cast<double>(testingSignal + testingBackground);

    std::cout << "Training baseline accuracy: " << trainingBaselineAccuracy << "\n";
    std::cout << "Testing baseline accuracy: " << testingBaselineAccuracy << "\n";

    logLine("");
    logLine("--- BASELINE ---");
    logValue("Training baseline accuracy (always background)", trainingBaselineAccuracy);
    logValue("Testing baseline accuracy (always background)", testingBaselineAccuracy);

    if (trainingSignal == 0 || trainingBackground == 0)
        throw std::runtime_error("Training sample does not contain both classes");//small validation

    if (testingSignal == 0 || testingBackground == 0)
        throw std::runtime_error("Testing sample does not contain both classes");

    std::cout << "Training/testing class validation passed\n";
    std::cout << "Preparing TMVA training and testing trees\n";

    loader.PrepareTrainingAndTestTree(TCut(""), "SplitMode=Block:NormMode=None:!V");//Tell TMVA that the datasets are already prepared. TMVA performs no additional normalization of event populations. Our weighs was 1 in loading so we dont want to change them. Therefore: NormMode=None

    std::cout << "TMVA datasets prepared\n";

    gRandom->SetSeed(randomSeed);//ROOT/TMVA random operations used during BDT training

    std::cout << "ROOT random seed: " << randomSeed << "\n";

    {//Create the TMVA output file and Factory
        std::cout << "Creating TMVA output file: " << tmvaOutputFile << "\n";

        std::unique_ptr<TFile> output(TFile::Open(tmvaOutputFile.c_str(), "RECREATE"));

        if (!output || output->IsZombie())
            throw std::runtime_error("Cannot create TMVA output: " + tmvaOutputFile);//TMVA's training output is stored in this ROOT file

        std::cout << "Creating TMVA Factory\n";

        TMVA::Factory factory(
            factoryName.c_str(),
            output.get(),
            "!V:!Silent:Color:DrawProgressBar:AnalysisType=Classification"
        );//The Factory is TMVA's high-level training controller

        const std::string options = //Build the BDT configuration string
            "!H:!V"
            ":NTrees=" + std::to_string(numberOfTrees) +
            ":MaxDepth=" + std::to_string(maximumDepth) +
            ":MinNodeSize=" + std::to_string(minimumNodeSizePercent) + "%" +
            ":BoostType=Grad"
            ":Shrinkage=" + std::to_string(shrinkage) +
            ":UseBaggedBoost"
            ":BaggedSampleFraction=" + std::to_string(baggedSampleFraction) +
            ":SeparationType=GiniIndex"
            ":nCuts=" + std::to_string(numberOfCuts);

        std::cout << "BDTG configuration:"
                  << " NTrees=" << numberOfTrees
                  << " MaxDepth=" << maximumDepth
                  << " MinNodeSize=" << minimumNodeSizePercent << "%"
                  << " Shrinkage=" << shrinkage
                  << " BaggedSampleFraction=" << baggedSampleFraction
                  << " nCuts=" << numberOfCuts << "\n";

        std::cout << "Booking TMVA BDT method\n";

        if (!factory.BookMethod(&loader, TMVA::Types::kBDT, methodName.c_str(), options.c_str()))
            throw std::runtime_error("Cannot create TMVA BDT method");//Register the BDT with TMVA

        std::cout << "TMVA method booked successfully\n";
        std::cout << "Enabling TMVA multithreading with " << numberOfThreads << " threads\n";

        TMVA::gConfig().EnableMT(numberOfThreads);

        try {
            std::cout << "TMVA training START\n";
            factory.TrainAllMethods();
            factory.TestAllMethods();
            factory.EvaluateAllMethods();
            std::cout << "TMVA training END\n";
        } catch (...) {
            std::cout << "TMVA training failed, disabling TMVA multithreading\n";
            TMVA::gConfig().DisableMT();
            throw;
        }

        std::cout << "Disabling TMVA multithreading\n";
        TMVA::gConfig().DisableMT();

        std::cout << "Retrieving trained BDT method\n";

        auto* method = dynamic_cast<TMVA::MethodBDT*>(
            factory.GetMethod(datasetName.c_str(), methodName.c_str())
        );//Retrieve the trained BDT object

        if (!method)
            throw std::runtime_error("Cannot retrieve trained TMVA BDT method");

        saveBdtHistory(*method, historyRootFile);

        std::cout << "Trained BDT method retrieved successfully\n";
        std::cout << "Writing TMVA output ROOT file\n";

        output->cd();
        output->Write();//Write TMVA output

        std::cout << "TMVA output ROOT file written\n";
    }

    const std::string weightsFile =
        "MlTemp/" + datasetName + "/weights/" +
        factoryName + "_" + methodName + ".weights.xml";//Save weights in the file.

    std::cout << "Expected weights file: " << weightsFile << "\n";
    std::cout << "Checking that model weights were created\n";

    if (!std::ifstream(weightsFile))
        throw std::runtime_error("TMVA model was not created: " + weightsFile);

    std::cout << "Model weights found successfully\n";
    std::cout << "trainDrellYanBdt END\n";

    return weightsFile;
}

struct PredictionResult {
    double truePositive = 0.0, trueNegative = 0.0, falsePositive = 0.0, falseNegative = 0.0;
    ULong64_t evaluatedEvents = 0;
    std::vector<std::pair<float, int>> scoredEvents;
    std::shared_ptr<std::unordered_set<ULong64_t>> selectedIndices = std::make_shared<std::unordered_set<ULong64_t>>();
    std::vector<ULong64_t> rejectedIndices;
};

PredictionResult RunMcDrellYanBdtPrediction(
    const std::vector<std::string>& features, ROOT::RDF::RNode evaluationDf,
    const std::string& weightsFile, const std::string& methodName, double decisionThreshold)
{
    std::cout << "Creating lazy Take actions for evaluation features\n";

    std::vector<ROOT::RDF::RResultPtr<std::vector<Float_t>>> columns;
    columns.reserve(features.size());

    for (const auto& feature : features) columns.emplace_back(evaluationDf.Take<Float_t>(feature));

    auto labels = evaluationDf.Take<bool>("IsDyProcess");
    auto indices = evaluationDf.Take<ULong64_t>("Index");

    std::vector<ROOT::RDF::RResultHandle> handles;
    handles.reserve(columns.size() + 2);

    for (auto& column : columns) handles.emplace_back(column);
    handles.emplace_back(labels);
    handles.emplace_back(indices);

    ROOT::RDF::RunGraphs(handles);

    std::cout << "Evaluation rows loaded: " << labels->size() << "\n";
    std::cout << "Creating TMVA Reader\n";

    std::vector<Float_t> featureValues(features.size(), 0.0f);
    TMVA::Reader reader("!Color:!Silent");

    for (size_t i = 0; i < features.size(); ++i)
        reader.AddVariable(features[i].c_str(), &featureValues[i]);

    std::cout << "Loading model from: " << weightsFile << "\n";

    if (!reader.BookMVA(methodName.c_str(), weightsFile.c_str()))
        throw std::runtime_error("Cannot load TMVA model: " + weightsFile);

    std::cout << "Model loaded\n";
    std::cout << "Starting event-by-event model evaluation\n";

    PredictionResult result;

    for (size_t entry = 0; entry < labels->size(); ++entry) {
        bool valid = true;

        for (size_t i = 0; i < features.size(); ++i) {
            featureValues[i] = columns[i]->at(entry);
            valid &= std::isfinite(featureValues[i]);
        }

        if (!valid) continue;

        const bool isDyProcess = labels->at(entry);
        const Float_t dyScore = reader.EvaluateMVA(methodName.c_str());

        if (!std::isfinite(dyScore)) continue;

        const bool predictedDy = dyScore >= decisionThreshold;

        if ( isDyProcess &&  predictedDy) ++result.truePositive;
        else if (!isDyProcess && !predictedDy) ++result.trueNegative;
        else if (!isDyProcess &&  predictedDy) ++result.falsePositive;
        else ++result.falseNegative;

        if (predictedDy) result.selectedIndices->insert(indices->at(entry));
        else result.rejectedIndices.push_back(indices->at(entry));

        result.scoredEvents.emplace_back(dyScore, isDyProcess ? 1 : 0);
        ++result.evaluatedEvents;
    }

    std::cout << "Event-by-event evaluation completed\n";
    return result;
}

void SaveBdtHistogram(TH1D& histogram, const std::string& file, bool logY = false)
{
    std::cout << "Saving histogram: " << file << "\n";

    TCanvas canvas(("canvas_" + std::string(histogram.GetName())).c_str(), "", 1000, 800);
    canvas.SetLeftMargin(0.14);
    canvas.SetBottomMargin(0.13);
    canvas.SetTicks(1, 1);

    if (logY) {
        canvas.SetLogy();
        histogram.SetMinimum(0.5);
    }

    histogram.SetStats(false);
    histogram.SetLineWidth(2);
    histogram.Draw("HIST");
    canvas.SaveAs(file.c_str());

    logValue("Evaluation histogram saved", file);
}

void SaveModelHistogram(
    TH1D& histogram, std::string file, const std::string& modelTag, bool logY = false)
{
    if (modelTag == "nn") {
        std::string title = histogram.GetTitle();
        if (title.rfind("BDT ", 0) == 0) {
            title.replace(0, 3, "NN");
            histogram.SetTitle(title.c_str());
        }

        std::string name = histogram.GetName();
        if (name.rfind("nn_", 0) != 0)
            histogram.SetName(("nn_" + name).c_str());

        const std::string predictedPrefix = "Images/bdt_predicted_";
        const std::string falsePrefix = "Images/model_false_";
        if (file.rfind(predictedPrefix, 0) == 0)
            file.replace(0, predictedPrefix.size(), "Images/nn_predicted_");
        else if (file.rfind(falsePrefix, 0) == 0)
            file.replace(0, falsePrefix.size(), "Images/nn_model_false_");
    } else if (modelTag != "bdt") {
        throw std::runtime_error("Unknown histogram model tag: " + modelTag);
    }

    SaveBdtHistogram(histogram, file, logY);
}

void CreateBdtPredictionHistograms(
    ROOT::RDF::RNode histogramDf,
    const std::shared_ptr<std::unordered_set<ULong64_t>>& selectedIndices,
    const std::string& modelTag = "bdt")
{
    logLine("");
    logLine("--- CREATE HISTOGRAMS ---");

    auto predictedDf = histogramDf
        .Filter([selectedIndices](ULong64_t index) {
            return selectedIndices->find(index) != selectedIndices->end();
        }, {"Index"})
        .Filter([](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
                   const ROOT::VecOps::RVec<float>& phi) {
            return pt.size() >= 2 && pt.size() == eta.size() && pt.size() == phi.size();
        }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("EvaluationMuonKinematics",
            [](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
               const ROOT::VecOps::RVec<float>& phi) {
                int lead = -1, sub = -1;

                for (size_t i = 0; i < pt.size(); ++i) {
                    if (lead < 0 || pt[i] > pt[lead]) { sub = lead; lead = i; }
                    else if (sub < 0 || pt[i] > pt[sub]) sub = i;
                }

                return ROOT::VecOps::RVec<float>{
                    pt[lead], eta[lead], phi[lead], pt[sub], eta[sub], phi[sub]
                };
            }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("LeadingMuon_pt", "EvaluationMuonKinematics[0]")
        .Define("LeadingMuon_eta", "EvaluationMuonKinematics[1]")
        .Define("LeadingMuon_phi", "EvaluationMuonKinematics[2]")
        .Define("SubleadingMuon_pt", "EvaluationMuonKinematics[3]")
        .Define("SubleadingMuon_eta", "EvaluationMuonKinematics[4]")
        .Define("SubleadingMuon_phi", "EvaluationMuonKinematics[5]")
        .Define("EvaluationDimuonKinematics",
            [](float pt1, float eta1, float phi1, float pt2, float eta2, float phi2) {
                ROOT::Math::PtEtaPhiMVector a(pt1, eta1, phi1, 0.105658);
                ROOT::Math::PtEtaPhiMVector b(pt2, eta2, phi2, 0.105658);
                const auto d = a + b;

                return ROOT::VecOps::RVec<float>{
                    static_cast<float>(d.M()), static_cast<float>(d.Pt()),
                    static_cast<float>(d.Rapidity()), static_cast<float>(d.Phi())
                };
            }, {"LeadingMuon_pt", "LeadingMuon_eta", "LeadingMuon_phi",
                "SubleadingMuon_pt", "SubleadingMuon_eta", "SubleadingMuon_phi"})
        .Define("Dimuon_mass", "EvaluationDimuonKinematics[0]")
        .Define("Dimuon_pt", "EvaluationDimuonKinematics[1]")
        .Define("Dimuon_rapidity", "EvaluationDimuonKinematics[2]")
        .Define("Dimuon_phi", "EvaluationDimuonKinematics[3]");

    auto histogramEventCount = predictedDf.Count();

    auto hLeadingPt  = predictedDf.Histo1D({"bdt_LeadingMuon_pt", "BDT predicted DY;Leading muon p_{T} [GeV];Events", 100, 0, 140}, "LeadingMuon_pt");
    auto hLeadingEta = predictedDf.Histo1D({"bdt_LeadingMuon_eta", "BDT predicted DY;Leading muon #eta;Events", 100, -2.4, 2.4}, "LeadingMuon_eta");
    auto hLeadingPhi = predictedDf.Histo1D({"bdt_LeadingMuon_phi", "BDT predicted DY;Leading muon #phi [rad];Events", 100, -3.2, 3.2}, "LeadingMuon_phi");

    auto hSubPt  = predictedDf.Histo1D({"bdt_SubleadingMuon_pt", "BDT predicted DY;Subleading muon p_{T} [GeV];Events", 100, 0, 140}, "SubleadingMuon_pt");
    auto hSubEta = predictedDf.Histo1D({"bdt_SubleadingMuon_eta", "BDT predicted DY;Subleading muon #eta;Events", 100, -2.4, 2.4}, "SubleadingMuon_eta");
    auto hSubPhi = predictedDf.Histo1D({"bdt_SubleadingMuon_phi", "BDT predicted DY;Subleading muon #phi [rad];Events", 100, -3.2, 3.2}, "SubleadingMuon_phi");

    auto hMass = predictedDf.Histo1D({"bdt_Dimuon_mass", "BDT predicted DY;Dimuon mass [GeV];Events", 100, 50, 150}, "Dimuon_mass");
    auto hPt   = predictedDf.Histo1D({"bdt_Dimuon_pt", "BDT predicted DY;Dimuon p_{T} [GeV];Events", 100, 0, 200}, "Dimuon_pt");
    auto hRap  = predictedDf.Histo1D({"bdt_Dimuon_rapidity", "BDT predicted DY;Dimuon rapidity;Events", 100, -3, 3}, "Dimuon_rapidity");
    auto hPhi  = predictedDf.Histo1D({"bdt_Dimuon_phi", "BDT predicted DY;Dimuon #phi [rad];Events", 100, -3.2, 3.2}, "Dimuon_phi");

    std::vector<ROOT::RDF::RResultHandle> handles = {
        histogramEventCount, hLeadingPt, hLeadingEta, hLeadingPhi,
        hSubPt, hSubEta, hSubPhi, hMass, hPt, hRap, hPhi
    };

    ROOT::RDF::RunGraphs(handles);

    std::cout << "Events used for histograms: " << *histogramEventCount << "\n";
    logValue("Events used for histograms", *histogramEventCount);

    gSystem->mkdir("Images", true);

    SaveBdtHistogram(*hLeadingPt,  "Images/bdt_predicted_LeadingMuon_pt.png");
    SaveBdtHistogram(*hLeadingEta, "Images/bdt_predicted_LeadingMuon_eta.png");
    SaveBdtHistogram(*hLeadingPhi, "Images/bdt_predicted_LeadingMuon_phi.png");
    SaveBdtHistogram(*hSubPt,      "Images/bdt_predicted_SubleadingMuon_pt.png");
    SaveBdtHistogram(*hSubEta,     "Images/bdt_predicted_SubleadingMuon_eta.png");
    SaveBdtHistogram(*hSubPhi,     "Images/bdt_predicted_SubleadingMuon_phi.png");
    SaveBdtHistogram(*hMass,       "Images/bdt_predicted_Dimuon_mass.png");
    SaveBdtHistogram(*hMass,       "Images/bdt_predicted_Dimuon_mass_log.png", true);
    SaveBdtHistogram(*hPt,         "Images/bdt_predicted_Dimuon_pt.png");
    SaveBdtHistogram(*hRap,        "Images/bdt_predicted_Dimuon_rapidity.png");
    SaveBdtHistogram(*hPhi,        "Images/bdt_predicted_Dimuon_phi.png");
}

void CreateBdtDifferenceHistograms(
    ROOT::RDF::RNode histogramDf,
    const std::shared_ptr<std::unordered_set<ULong64_t>>& selectedIndices)
{
    logLine("");
    logLine("--- CREATE MODEL DIFFERENCE HISTOGRAMS ---");

    auto modelDiffDf = histogramDf
        .Filter([](bool isDy) { return isDy; }, {"IsDyProcess"})
        .Filter([selectedIndices](ULong64_t index) {
            return selectedIndices->find(index) == selectedIndices->end();
        }, {"Index"})
        .Filter([](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
                   const ROOT::VecOps::RVec<float>& phi) {
            return pt.size() >= 2 && pt.size() == eta.size() && pt.size() == phi.size();
        }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("ModelDiffMuonKinematics",
            [](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
               const ROOT::VecOps::RVec<float>& phi) {
                int lead = -1, sub = -1;

                for (size_t i = 0; i < pt.size(); ++i) {
                    if (lead < 0 || pt[i] > pt[lead]) { sub = lead; lead = i; }
                    else if (sub < 0 || pt[i] > pt[sub]) sub = i;
                }

                return ROOT::VecOps::RVec<float>{
                    pt[lead], eta[lead], phi[lead], pt[sub], eta[sub], phi[sub]
                };
            }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("ModelDiff_LeadingMuon_pt", "ModelDiffMuonKinematics[0]")
        .Define("ModelDiff_LeadingMuon_eta", "ModelDiffMuonKinematics[1]")
        .Define("ModelDiff_LeadingMuon_phi", "ModelDiffMuonKinematics[2]")
        .Define("ModelDiff_SubleadingMuon_pt", "ModelDiffMuonKinematics[3]")
        .Define("ModelDiff_SubleadingMuon_eta", "ModelDiffMuonKinematics[4]")
        .Define("ModelDiff_SubleadingMuon_phi", "ModelDiffMuonKinematics[5]")
        .Define("ModelDiffDimuonKinematics",
            [](float pt1, float eta1, float phi1, float pt2, float eta2, float phi2) {
                ROOT::Math::PtEtaPhiMVector a(pt1, eta1, phi1, 0.105658);
                ROOT::Math::PtEtaPhiMVector b(pt2, eta2, phi2, 0.105658);
                const auto d = a + b;

                return ROOT::VecOps::RVec<float>{
                    static_cast<float>(d.M()), static_cast<float>(d.Pt()),
                    static_cast<float>(d.Rapidity()), static_cast<float>(d.Phi())
                };
            }, {"ModelDiff_LeadingMuon_pt", "ModelDiff_LeadingMuon_eta", "ModelDiff_LeadingMuon_phi",
                "ModelDiff_SubleadingMuon_pt", "ModelDiff_SubleadingMuon_eta", "ModelDiff_SubleadingMuon_phi"})
        .Define("ModelDiff_Dimuon_mass", "ModelDiffDimuonKinematics[0]")
        .Define("ModelDiff_Dimuon_pt", "ModelDiffDimuonKinematics[1]")
        .Define("ModelDiff_Dimuon_rapidity", "ModelDiffDimuonKinematics[2]")
        .Define("ModelDiff_Dimuon_phi", "ModelDiffDimuonKinematics[3]");

    auto modelDiffCount = modelDiffDf.Count();

    auto hLeadingPt  = modelDiffDf.Histo1D({"model_diff_LeadingMuon_pt", "Hard filter DY missed by BDT;Leading muon p_{T} [GeV];Events", 100, 0, 140}, "ModelDiff_LeadingMuon_pt");
    auto hLeadingEta = modelDiffDf.Histo1D({"model_diff_LeadingMuon_eta", "Hard filter DY missed by BDT;Leading muon #eta;Events", 100, -2.4, 2.4}, "ModelDiff_LeadingMuon_eta");
    auto hLeadingPhi = modelDiffDf.Histo1D({"model_diff_LeadingMuon_phi", "Hard filter DY missed by BDT;Leading muon #phi [rad];Events", 100, -3.2, 3.2}, "ModelDiff_LeadingMuon_phi");

    auto hSubPt  = modelDiffDf.Histo1D({"model_diff_SubleadingMuon_pt", "Hard filter DY missed by BDT;Subleading muon p_{T} [GeV];Events", 100, 0, 140}, "ModelDiff_SubleadingMuon_pt");
    auto hSubEta = modelDiffDf.Histo1D({"model_diff_SubleadingMuon_eta", "Hard filter DY missed by BDT;Subleading muon #eta;Events", 100, -2.4, 2.4}, "ModelDiff_SubleadingMuon_eta");
    auto hSubPhi = modelDiffDf.Histo1D({"model_diff_SubleadingMuon_phi", "Hard filter DY missed by BDT;Subleading muon #phi [rad];Events", 100, -3.2, 3.2}, "ModelDiff_SubleadingMuon_phi");

    auto hMass = modelDiffDf.Histo1D({"model_diff_Dimuon_mass", "Hard filter DY missed by BDT;Dimuon mass [GeV];Events", 100, 50, 150}, "ModelDiff_Dimuon_mass");
    auto hPt   = modelDiffDf.Histo1D({"model_diff_Dimuon_pt", "Hard filter DY missed by BDT;Dimuon p_{T} [GeV];Events", 100, 0, 200}, "ModelDiff_Dimuon_pt");
    auto hRap  = modelDiffDf.Histo1D({"model_diff_Dimuon_rapidity", "Hard filter DY missed by BDT;Dimuon rapidity;Events", 100, -3, 3}, "ModelDiff_Dimuon_rapidity");
    auto hPhi  = modelDiffDf.Histo1D({"model_diff_Dimuon_phi", "Hard filter DY missed by BDT;Dimuon #phi [rad];Events", 100, -3.2, 3.2}, "ModelDiff_Dimuon_phi");

    std::vector<ROOT::RDF::RResultHandle> handles = {
        modelDiffCount, hLeadingPt, hLeadingEta, hLeadingPhi,
        hSubPt, hSubEta, hSubPhi, hMass, hPt, hRap, hPhi
    };

    ROOT::RDF::RunGraphs(handles);

    std::cout << "Hard-filter DY events missed by model: " << *modelDiffCount << "\n";
    logValue("Hard-filter DY events missed by model", *modelDiffCount);

    SaveBdtHistogram(*hLeadingPt,  "Images/model_diff_LeadingMuon_pt.png");
    SaveBdtHistogram(*hLeadingEta, "Images/model_diff_LeadingMuon_eta.png");
    SaveBdtHistogram(*hLeadingPhi, "Images/model_diff_LeadingMuon_phi.png");
    SaveBdtHistogram(*hSubPt,      "Images/model_diff_SubleadingMuon_pt.png");
    SaveBdtHistogram(*hSubEta,     "Images/model_diff_SubleadingMuon_eta.png");
    SaveBdtHistogram(*hSubPhi,     "Images/model_diff_SubleadingMuon_phi.png");
    SaveBdtHistogram(*hMass,       "Images/model_diff_Dimuon_mass.png");
    SaveBdtHistogram(*hPt,         "Images/model_diff_Dimuon_pt.png");
    SaveBdtHistogram(*hRap,        "Images/model_diff_Dimuon_rapidity.png");
    SaveBdtHistogram(*hPhi,        "Images/model_diff_Dimuon_phi.png");
}

void CreateBdtFalseHistograms(
    ROOT::RDF::RNode evaluationDf, std::vector<ULong64_t> rejectedIndices,
    double trueNegative, double falseNegative, double falseHistogramUsagePercentage,
    unsigned randomSeed, const std::string& modelTag = "bdt")
{
    const size_t falseSampleSize = static_cast<size_t>(
        std::llround((falseHistogramUsagePercentage / 100.0) * rejectedIndices.size()));

    std::sort(rejectedIndices.begin(), rejectedIndices.end());

    std::mt19937 falseGenerator(randomSeed);
    std::shuffle(rejectedIndices.begin(), rejectedIndices.end(), falseGenerator);
    rejectedIndices.resize(falseSampleSize);

    auto falseIndices = std::make_shared<std::unordered_set<ULong64_t>>(
        rejectedIndices.begin(), rejectedIndices.end());

    logLine("");
    logLine("--- CREATE MODEL FALSE HISTOGRAMS ---");
    logValue("Non-DY histogram usage [%]", falseHistogramUsagePercentage);
    logValue("Evaluated non-DY predictions", trueNegative + falseNegative);
    logValue("Sampled non-DY predictions before muon requirements", falseSampleSize);

    auto modelFalseDf = evaluationDf
        .Filter([falseIndices](ULong64_t index) {
            return falseIndices->find(index) != falseIndices->end();
        }, {"Index"})
        .Filter([](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
                   const ROOT::VecOps::RVec<float>& phi) {
            return pt.size() >= 2 && pt.size() == eta.size() && pt.size() == phi.size();
        }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("ModelFalseMuonKinematics",
            [](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
               const ROOT::VecOps::RVec<float>& phi) {
                int lead = -1, sub = -1;

                for (size_t i = 0; i < pt.size(); ++i) {
                    if (lead < 0 || pt[i] > pt[lead]) { sub = lead; lead = i; }
                    else if (sub < 0 || pt[i] > pt[sub]) sub = i;
                }

                return ROOT::VecOps::RVec<float>{
                    pt[lead], eta[lead], phi[lead], pt[sub], eta[sub], phi[sub]
                };
            }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("ModelFalse_LeadingMuon_pt", "ModelFalseMuonKinematics[0]")
        .Define("ModelFalse_LeadingMuon_eta", "ModelFalseMuonKinematics[1]")
        .Define("ModelFalse_LeadingMuon_phi", "ModelFalseMuonKinematics[2]")
        .Define("ModelFalse_SubleadingMuon_pt", "ModelFalseMuonKinematics[3]")
        .Define("ModelFalse_SubleadingMuon_eta", "ModelFalseMuonKinematics[4]")
        .Define("ModelFalse_SubleadingMuon_phi", "ModelFalseMuonKinematics[5]")
        .Define("ModelFalseDimuonKinematics",
            [](float pt1, float eta1, float phi1, float pt2, float eta2, float phi2) {
                ROOT::Math::PtEtaPhiMVector a(pt1, eta1, phi1, 0.105658);
                ROOT::Math::PtEtaPhiMVector b(pt2, eta2, phi2, 0.105658);
                const auto d = a + b;

                return ROOT::VecOps::RVec<float>{
                    static_cast<float>(d.M()), static_cast<float>(d.Pt()),
                    static_cast<float>(d.Rapidity()), static_cast<float>(d.Phi())
                };
            }, {"ModelFalse_LeadingMuon_pt", "ModelFalse_LeadingMuon_eta", "ModelFalse_LeadingMuon_phi",
                "ModelFalse_SubleadingMuon_pt", "ModelFalse_SubleadingMuon_eta", "ModelFalse_SubleadingMuon_phi"})
        .Define("ModelFalse_Dimuon_mass", "ModelFalseDimuonKinematics[0]")
        .Define("ModelFalse_Dimuon_pt", "ModelFalseDimuonKinematics[1]")
        .Define("ModelFalse_Dimuon_rapidity", "ModelFalseDimuonKinematics[2]")
        .Define("ModelFalse_Dimuon_phi", "ModelFalseDimuonKinematics[3]");

    auto modelFalseCount = modelFalseDf.Count();

    auto hLeadingPt  = modelFalseDf.Histo1D({"model_false_LeadingMuon_pt", "BDT predicted non-DY;Leading muon p_{T} [GeV];Events", 100, 0, 140}, "ModelFalse_LeadingMuon_pt");
    auto hLeadingEta = modelFalseDf.Histo1D({"model_false_LeadingMuon_eta", "BDT predicted non-DY;Leading muon #eta;Events", 100, -2.4, 2.4}, "ModelFalse_LeadingMuon_eta");
    auto hLeadingPhi = modelFalseDf.Histo1D({"model_false_LeadingMuon_phi", "BDT predicted non-DY;Leading muon #phi [rad];Events", 100, -3.2, 3.2}, "ModelFalse_LeadingMuon_phi");

    auto hSubPt  = modelFalseDf.Histo1D({"model_false_SubleadingMuon_pt", "BDT predicted non-DY;Subleading muon p_{T} [GeV];Events", 100, 0, 140}, "ModelFalse_SubleadingMuon_pt");
    auto hSubEta = modelFalseDf.Histo1D({"model_false_SubleadingMuon_eta", "BDT predicted non-DY;Subleading muon #eta;Events", 100, -2.4, 2.4}, "ModelFalse_SubleadingMuon_eta");
    auto hSubPhi = modelFalseDf.Histo1D({"model_false_SubleadingMuon_phi", "BDT predicted non-DY;Subleading muon #phi [rad];Events", 100, -3.2, 3.2}, "ModelFalse_SubleadingMuon_phi");

    auto hMass = modelFalseDf.Histo1D({"model_false_Dimuon_mass", "BDT predicted non-DY;Dimuon mass [GeV];Events", 100, 50, 150}, "ModelFalse_Dimuon_mass");
    auto hPt   = modelFalseDf.Histo1D({"model_false_Dimuon_pt", "BDT predicted non-DY;Dimuon p_{T} [GeV];Events", 100, 0, 200}, "ModelFalse_Dimuon_pt");
    auto hRap  = modelFalseDf.Histo1D({"model_false_Dimuon_rapidity", "BDT predicted non-DY;Dimuon rapidity;Events", 100, -3, 3}, "ModelFalse_Dimuon_rapidity");
    auto hPhi  = modelFalseDf.Histo1D({"model_false_Dimuon_phi", "BDT predicted non-DY;Dimuon #phi [rad];Events", 100, -3.2, 3.2}, "ModelFalse_Dimuon_phi");

    std::vector<ROOT::RDF::RResultHandle> handles = {
        modelFalseCount, hLeadingPt, hLeadingEta, hLeadingPhi,
        hSubPt, hSubEta, hSubPhi, hMass, hPt, hRap, hPhi
    };

    ROOT::RDF::RunGraphs(handles);

    std::cout << "Sampled non-DY events with at least two muons: " << *modelFalseCount << "\n";
    logValue("Sampled non-DY events with at least two muons", *modelFalseCount);

    SaveBdtHistogram(*hLeadingPt,  "Images/model_false_LeadingMuon_pt.png");
    SaveBdtHistogram(*hLeadingEta, "Images/model_false_LeadingMuon_eta.png");
    SaveBdtHistogram(*hLeadingPhi, "Images/model_false_LeadingMuon_phi.png");
    SaveBdtHistogram(*hSubPt,      "Images/model_false_SubleadingMuon_pt.png");
    SaveBdtHistogram(*hSubEta,     "Images/model_false_SubleadingMuon_eta.png");
    SaveBdtHistogram(*hSubPhi,     "Images/model_false_SubleadingMuon_phi.png");
    SaveBdtHistogram(*hMass,       "Images/model_false_Dimuon_mass.png");
    SaveBdtHistogram(*hPt,         "Images/model_false_Dimuon_pt.png");
    SaveBdtHistogram(*hRap,        "Images/model_false_Dimuon_rapidity.png");
    SaveBdtHistogram(*hPhi,        "Images/model_false_Dimuon_phi.png");
}

void CreateEvaluationDataHistograms(ROOT::RDF::RNode testingDf)
{
    ROOT::RDF::RNode unfilteredDf = testingDf
        .Filter([](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
                   const ROOT::VecOps::RVec<float>& phi) {
            return pt.size() >= 2 && pt.size() == eta.size() && pt.size() == phi.size();
        }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("UnfilteredKinematics",
            [](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
               const ROOT::VecOps::RVec<float>& phi) {
                size_t lead = 0, sub = 1;

                if (pt[sub] > pt[lead]) std::swap(lead, sub);

                for (size_t i = 2; i < pt.size(); ++i) {
                    if (pt[i] > pt[lead]) { sub = lead; lead = i; }
                    else if (pt[i] > pt[sub]) sub = i;
                }

                ROOT::Math::PtEtaPhiMVector a(pt[lead], eta[lead], phi[lead], 0.105658);
                ROOT::Math::PtEtaPhiMVector b(pt[sub], eta[sub], phi[sub], 0.105658);
                const auto d = a + b;

                return ROOT::VecOps::RVec<float>{
                    pt[lead], eta[lead], phi[lead], pt[sub], eta[sub], phi[sub],
                    static_cast<float>(d.M()), static_cast<float>(d.Pt()),
                    static_cast<float>(d.Rapidity()), static_cast<float>(d.Phi())
                };
            }, {"Muon_pt", "Muon_eta", "Muon_phi"});

    struct InputHistogram {
        const char* name;
        const char* axis;
        double minimum, maximum;
    };

    const InputHistogram inputHistograms[] = {
        {"LeadingMuon_pt",     "Leading muon p_{T} [GeV]",     0, 140},
        {"LeadingMuon_eta",    "Leading muon #eta",         -2.4, 2.4},
        {"LeadingMuon_phi",    "Leading muon #phi [rad]",   -3.2, 3.2},
        {"SubleadingMuon_pt",  "Subleading muon p_{T} [GeV]",  0, 140},
        {"SubleadingMuon_eta", "Subleading muon #eta",      -2.4, 2.4},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]",-3.2, 3.2},
        {"Dimuon_mass",        "Dimuon mass [GeV]",            50, 150},
        {"Dimuon_pt",          "Dimuon p_{T} [GeV]",            0, 200},
        {"Dimuon_rapidity",    "Dimuon rapidity",              -3, 3},
        {"Dimuon_phi",         "Dimuon #phi [rad]",          -3.2, 3.2}
    };

    auto inputCount = testingDf.Count();
    auto inputHistogramCount = unfilteredDf.Count();

    std::vector<ROOT::RDF::RResultPtr<TH1D>> inputHists;
    std::vector<ROOT::RDF::RResultHandle> handles{inputCount, inputHistogramCount};

    for (size_t i = 0; i < 10; ++i) {
        const auto& spec = inputHistograms[i];
        const std::string name = "unfiltered_" + std::string(spec.name);
        const std::string title = "Input before model selection;" + std::string(spec.axis) + ";Events";

        unfilteredDf = unfilteredDf.Define(name, "UnfilteredKinematics[" + std::to_string(i) + "]");

        inputHists.emplace_back(
            unfilteredDf.Histo1D({name.c_str(), title.c_str(), 100, spec.minimum, spec.maximum}, name));

        handles.emplace_back(inputHists.back());
    }

    ROOT::RDF::RunGraphs(handles);

    std::cout << "Events passed into evaluation: " << *inputCount << '\n';
    std::cout << "Input events with at least two muons: " << *inputHistogramCount << '\n';

    logValue("Events passed into evaluation", *inputCount);
    logValue("Input events with at least two muons", *inputHistogramCount);

    gSystem->mkdir("Images", true);

    for (size_t i = 0; i < inputHists.size(); ++i)
        SaveBdtHistogram(*inputHists[i], "Images/unfiltered_" + std::string(inputHistograms[i].name) + ".png");

    SaveBdtHistogram(*inputHists[6], "Images/unfiltered_Dimuon_mass_log.png", true);
}

void CreateBackgroundPredictionHistograms(
    ROOT::RDF::RNode testingDf,
    const std::shared_ptr<std::unordered_set<ULong64_t>>& selectedIndices,
    const std::vector<std::string>& backgroundFilesPaths)
{
    struct HistSpec { const char* name; const char* axis; double min, max; };

    const HistSpec specs[] = {
        {"LeadingMuon_pt",     "Leading muon p_{T} [GeV]",      0, 140},
        {"LeadingMuon_eta",    "Leading muon #eta",          -2.4, 2.4},
        {"LeadingMuon_phi",    "Leading muon #phi [rad]",    -3.2, 3.2},
        {"SubleadingMuon_pt",  "Subleading muon p_{T} [GeV]",   0, 140},
        {"SubleadingMuon_eta", "Subleading muon #eta",       -2.4, 2.4},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]", -3.2, 3.2},
        {"Dimuon_mass",        "Dimuon mass [GeV]",             50, 150},
        {"Dimuon_pt",          "Dimuon p_{T} [GeV]",             0, 200},
        {"Dimuon_rapidity",    "Dimuon rapidity",               -3, 3},
        {"Dimuon_phi",         "Dimuon #phi [rad]",           -3.2, 3.2}
    };

    std::vector<std::string> names;
    std::vector<ROOT::RDF::RResultPtr<ULong64_t>> counts;
    std::vector<std::vector<ROOT::RDF::RResultPtr<TH1D>>> allHists;
    std::vector<ROOT::RDF::RResultHandle> handles;

    for (size_t bg = 0; bg < backgroundFilesPaths.size(); ++bg) {
        std::string name = backgroundFilesPaths[bg];
        const size_t slash = name.find_last_of("/\\");
        if (slash != std::string::npos) name = name.substr(slash + 1);

        const std::string suffix = "_xrootd_files.txt";
        if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
            name.erase(name.size() - suffix.size());

        const UInt_t fileClass = static_cast<UInt_t>(bg + 2);

        auto df = testingDf
            .Filter([fileClass](UInt_t value) { return value == fileClass; }, {"FILE_CLASSIFICATOR"})
            .Filter([selectedIndices](ULong64_t index) { return selectedIndices->find(index) != selectedIndices->end(); }, {"Index"})
            .Filter([](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
                       const ROOT::VecOps::RVec<float>& phi) {
                return pt.size() >= 2 && pt.size() == eta.size() && pt.size() == phi.size();
            }, {"Muon_pt", "Muon_eta", "Muon_phi"})
            .Define("BackgroundModelTrueKinematics",
                [](const ROOT::VecOps::RVec<float>& pt, const ROOT::VecOps::RVec<float>& eta,
                   const ROOT::VecOps::RVec<float>& phi) {
                    int lead = -1, sub = -1;

                    for (size_t i = 0; i < pt.size(); ++i) {
                        if (lead < 0 || pt[i] > pt[lead]) { sub = lead; lead = i; }
                        else if (sub < 0 || pt[i] > pt[sub]) sub = i;
                    }

                    ROOT::Math::PtEtaPhiMVector a(pt[lead], eta[lead], phi[lead], 0.105658);
                    ROOT::Math::PtEtaPhiMVector b(pt[sub], eta[sub], phi[sub], 0.105658);
                    const auto d = a + b;

                    return ROOT::VecOps::RVec<float>{
                        pt[lead], eta[lead], phi[lead], pt[sub], eta[sub], phi[sub],
                        static_cast<float>(d.M()), static_cast<float>(d.Pt()),
                        static_cast<float>(d.Rapidity()), static_cast<float>(d.Phi())
                    };
                }, {"Muon_pt", "Muon_eta", "Muon_phi"});

        auto count = df.Count();
        handles.emplace_back(count);
        counts.emplace_back(count);

        std::vector<ROOT::RDF::RResultPtr<TH1D>> hists;

        for (size_t i = 0; i < 10; ++i) {
            const std::string column = name + "_model_true_" + specs[i].name;
            df = df.Define(column, "BackgroundModelTrueKinematics[" + std::to_string(i) + "]");

            const std::string title = name + " model predicted DY;" + specs[i].axis + ";Events";
            hists.emplace_back(df.Histo1D({column.c_str(), title.c_str(), 100, specs[i].min, specs[i].max}, column));
            handles.emplace_back(hists.back());
        }

        names.emplace_back(name);
        allHists.emplace_back(std::move(hists));
    }

    ROOT::RDF::RunGraphs(handles);
    gSystem->mkdir("Images", true);

    for (size_t bg = 0; bg < names.size(); ++bg) {
        std::cout << names[bg] << " background predicted as DY: " << *counts[bg] << "\n";
        logValue(names[bg] + " background predicted as DY", *counts[bg]);

        for (size_t i = 0; i < 10; ++i)
            SaveBdtHistogram(*allHists[bg][i], "Images/" + names[bg] + "_model_true_" + specs[i].name + ".png");

        SaveBdtHistogram(*allHists[bg][6], "Images/" + names[bg] + "_model_true_Dimuon_mass_log.png", true);
    }
}

static void CreateBdtSourceStackHistograms(
    ROOT::RDF::RNode testingDf,
    const std::shared_ptr<std::unordered_set<ULong64_t>>& indices,
    const std::vector<std::string>& backgroundFilesPaths,
    const std::string& prefix,
    const std::string& title)
{
    struct HistSpec { const char* name; const char* axis; double min, max; };

    const HistSpec specs[] = {
        {"LeadingMuon_pt",     "Leading muon p_{T} [GeV]",       0, 140},
        {"LeadingMuon_eta",    "Leading muon #eta",           -2.4, 2.4},
        {"LeadingMuon_phi",    "Leading muon #phi [rad]",     -3.2, 3.2},
        {"SubleadingMuon_pt",  "Subleading muon p_{T} [GeV]",    0, 140},
        {"SubleadingMuon_eta", "Subleading muon #eta",        -2.4, 2.4},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]",  -3.2, 3.2},
        {"Dimuon_mass",        "Dimuon mass [GeV]",              50, 150},
        {"Dimuon_pt",          "Dimuon p_{T} [GeV]",               0, 200},
        {"Dimuon_rapidity",    "Dimuon rapidity",                 -3, 3},
        {"Dimuon_phi",         "Dimuon #phi [rad]",             -3.2, 3.2}
    };

    std::vector<std::string> sourceNames{"main_dy"};

    for (std::string path : backgroundFilesPaths) {
        const size_t slash = path.find_last_of("/\\");
        if (slash != std::string::npos) path = path.substr(slash + 1);

        const std::string suffix = "_xrootd_files.txt";
        if (path.size() >= suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0)
            path.erase(path.size() - suffix.size());

        sourceNames.push_back(path);
    }

    const std::vector<int> colors = {
        kAzure - 9, kOrange - 3, kGreen + 2, kSpring - 6, kViolet - 6,
        kMagenta - 7, kRed - 7, kCyan - 6, kGray + 1
    };

    auto df = testingDf
        .Filter([indices](ULong64_t index) {
            return indices->find(index) != indices->end();
        }, {"Index"})
        .Filter([](const ROOT::VecOps::RVec<float>& pt,
                   const ROOT::VecOps::RVec<float>& eta,
                   const ROOT::VecOps::RVec<float>& phi) {
            return pt.size() >= 2 && pt.size() == eta.size() && pt.size() == phi.size();
        }, {"Muon_pt", "Muon_eta", "Muon_phi"})
        .Define("BdtSourceKinematics",
            [](const ROOT::VecOps::RVec<float>& pt,
               const ROOT::VecOps::RVec<float>& eta,
               const ROOT::VecOps::RVec<float>& phi) {
                int lead = -1, sub = -1;

                for (size_t i = 0; i < pt.size(); ++i) {
                    if (lead < 0 || pt[i] > pt[lead]) { sub = lead; lead = i; }
                    else if (sub < 0 || pt[i] > pt[sub]) sub = i;
                }

                ROOT::Math::PtEtaPhiMVector a(pt[lead], eta[lead], phi[lead], 0.105658);
                ROOT::Math::PtEtaPhiMVector b(pt[sub], eta[sub], phi[sub], 0.105658);
                const auto d = a + b;

                return ROOT::VecOps::RVec<float>{
                    pt[lead], eta[lead], phi[lead], pt[sub], eta[sub], phi[sub],
                    static_cast<float>(d.M()), static_cast<float>(d.Pt()),
                    static_cast<float>(d.Rapidity()), static_cast<float>(d.Phi())
                };
            }, {"Muon_pt", "Muon_eta", "Muon_phi"});

    for (size_t i = 0; i < 10; ++i)
        df = df.Define("BdtSource_" + std::string(specs[i].name),
                       "BdtSourceKinematics[" + std::to_string(i) + "]");

    std::vector<std::vector<ROOT::RDF::RResultPtr<TH1D>>> hists(sourceNames.size());
    std::vector<ROOT::RDF::RResultPtr<ULong64_t>> counts;
    std::vector<ROOT::RDF::RResultHandle> handles;

    for (size_t source = 0; source < sourceNames.size(); ++source) {
        const UInt_t fileClass = static_cast<UInt_t>(source + 1);

        auto sourceDf = df.Filter(
            [fileClass](UInt_t value) { return value == fileClass; },
            {"FILE_CLASSIFICATOR"});

        counts.emplace_back(sourceDf.Count());
        handles.emplace_back(counts.back());

        for (size_t i = 0; i < 10; ++i) {
            const std::string column = "BdtSource_" + std::string(specs[i].name);
            const std::string histName = prefix + "_" + std::to_string(source) + "_" + specs[i].name;

            hists[source].emplace_back(sourceDf.Histo1D(
                {histName.c_str(), "", 100, specs[i].min, specs[i].max}, column));

            handles.emplace_back(hists[source].back());
        }
    }

    ROOT::RDF::RunGraphs(handles);
    gSystem->mkdir("Images", true);

    for (size_t source = 0; source < sourceNames.size(); ++source) {
        std::cout << title << " - " << sourceNames[source] << ": " << *counts[source] << '\n';
        logValue(title + " - " + sourceNames[source], *counts[source]);
    }

    auto save = [&](size_t i, bool logY = false) {
        const std::string canvasName = prefix + "_canvas_" + specs[i].name;
        TCanvas canvas(canvasName.c_str(), "", 1000, 800);
        canvas.SetLeftMargin(0.14);
        canvas.SetRightMargin(0.22);
        canvas.SetBottomMargin(0.13);
        canvas.SetTicks(1, 1);
        if (logY) canvas.SetLogy();

        const std::string stackName = prefix + "_stack_" + specs[i].name;
        const std::string stackTitle = title + ";" + specs[i].axis + ";Events";
        THStack stack(stackName.c_str(), stackTitle.c_str());
        TLegend legend(0.79, 0.52, 0.98, 0.90);
        legend.SetBorderSize(0);
        legend.SetFillStyle(0);

        for (size_t source = 0; source < sourceNames.size(); ++source) {
            TH1D* hist = hists[source][i].GetPtr();
            hist->SetFillColor(colors[source % colors.size()]);
            hist->SetLineColor(kBlack);
            hist->SetLineWidth(1);
            hist->SetStats(false);
            stack.Add(hist);
            legend.AddEntry(hist, sourceNames[source].c_str(), "f");
        }

        stack.Draw("HIST");
        if (logY) stack.SetMinimum(0.5);
        stack.GetXaxis()->SetTitle(specs[i].axis);
        stack.GetYaxis()->SetTitle("Events");
        legend.Draw();

        const std::string file = "Images/" + prefix + "_" + specs[i].name +
                                 (logY ? "_log.png" : ".png");

        canvas.SaveAs(file.c_str());
        logValue("Source stacked histogram saved", file);
    };

    for (size_t i = 0; i < 10; ++i) save(i);
    save(6, true);
}


void CreateBdtPositiveSourceHistograms(
    ROOT::RDF::RNode testingDf,
    const std::shared_ptr<std::unordered_set<ULong64_t>>& selectedIndices,
    const std::vector<std::string>& backgroundFilesPaths)
{
    CreateBdtSourceStackHistograms(
        testingDf, selectedIndices, backgroundFilesPaths,
        "bdt_positive_sources", "BDT predicted DY by source");
}


void CreateBdtRejectedSourceHistograms(
    ROOT::RDF::RNode testingDf,
    const std::vector<ULong64_t>& rejectedIndices,
    const std::vector<std::string>& backgroundFilesPaths)
{
    auto rejectedSet = std::make_shared<std::unordered_set<ULong64_t>>(
        rejectedIndices.begin(), rejectedIndices.end());

    CreateBdtSourceStackHistograms(
        testingDf, rejectedSet, backgroundFilesPaths,
        "bdt_rejected_sources", "BDT rejected as non-DY by source");
}

struct RealDataBdtPrediction {
    ULong64_t index;
    Float_t score;
    bool predictedDy;
};

std::vector<RealDataBdtPrediction> RunRealDataDrellYanBdtPrediction(
    const std::vector<std::string>& features, ROOT::RDF::RNode realDataDf,
    const std::string& weightsFile, const std::string& methodName, double decisionThreshold)
{
    if (features.empty()) throw std::runtime_error("Real-data BDT feature list is empty");
    if (!realDataDf.HasColumn("Index")) throw std::runtime_error("Real-data dataframe is missing Index");

    std::string featureExpression = "ROOT::VecOps::RVec<float>{";
    for (size_t i = 0; i < features.size(); ++i) {
        if (!realDataDf.HasColumn(features[i]))
            throw std::runtime_error("Missing real-data feature: " + features[i]);
        if (i > 0) featureExpression += ", ";
        featureExpression += features[i];
    }
    featureExpression += "}";

    std::vector<Float_t> featureValues(features.size(), 0.f);
    TMVA::Reader reader("!Color:!Silent");
    for (size_t i = 0; i < features.size(); ++i)
        reader.AddVariable(features[i].c_str(), &featureValues[i]);

    if (!reader.BookMVA(methodName.c_str(), weightsFile.c_str()))
        throw std::runtime_error("Cannot load TMVA model: " + weightsFile);

    using InputRow = std::pair<ULong64_t, ROOT::VecOps::RVec<float>>;
    auto predictionDf = realDataDf
        .Define("RealDataBdtFeatures", featureExpression)
        .Define("RealDataBdtRow", [](ULong64_t index, const ROOT::VecOps::RVec<float>& values) {
            return InputRow{index, values};
        }, {"Index", "RealDataBdtFeatures"});

    auto rows = predictionDf.Take<InputRow>("RealDataBdtRow");
    const auto& inputRows = *rows; // Executes the lazy graph once.

    std::vector<RealDataBdtPrediction> result;
    result.reserve(inputRows.size());

    for (const auto& row : inputRows) {
        bool valid = true;
        for (size_t i = 0; i < features.size(); ++i) {
            featureValues[i] = row.second[i];
            valid &= std::isfinite(featureValues[i]);
        }
        if (!valid) continue;

        const Float_t score = reader.EvaluateMVA(methodName.c_str());
        if (!std::isfinite(score)) continue;
        result.push_back({row.first, score, score >= decisionThreshold});
    }

    return result;
}


void CreateBdtRealDataMcComparisonHistograms(
    ROOT::RDF::RNode mcDf,
    ROOT::RDF::RNode realDf,
    const std::shared_ptr<std::unordered_set<ULong64_t>>& mcSelectedIndices,
    const std::vector<ULong64_t>& mcRejectedIndices,
    const std::vector<RealDataBdtPrediction>& realPrediction,
    const std::vector<double>& mcScales,
    const std::vector<std::string>& backgroundFilesPaths,
    const std::string& modelTag = "bdt")
{
    using IndexSet = std::unordered_set<ULong64_t>;
    using Hist = ROOT::RDF::RResultPtr<TH1D>;
    struct Spec { const char* name; const char* axis; double min, max; };
    struct Plot {
        std::string name, title, axis;
        Hist data;
        std::vector<Hist> mc;
    };

    const std::vector<Spec> specs = {
        {"LeadingMuon_pt",     "Leading muon p_{T} [GeV]",       0, 140},
        {"LeadingMuon_eta",    "Leading muon #eta",           -2.4, 2.4},
        {"LeadingMuon_phi",    "Leading muon #phi [rad]",     -3.2, 3.2},
        {"SubleadingMuon_pt",  "Subleading muon p_{T} [GeV]",    0, 140},
        {"SubleadingMuon_eta", "Subleading muon #eta",        -2.4, 2.4},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]",  -3.2, 3.2},
        {"Dimuon_mass",        "Dimuon mass [GeV]",             50, 150},
        {"Dimuon_pt",          "Dimuon p_{T} [GeV]",              0, 200},
        {"Dimuon_rapidity",    "Dimuon rapidity",                -3, 3},
        {"Dimuon_phi",         "Dimuon #phi [rad]",            -3.2, 3.2}
    };

    std::vector<std::string> sourceNames{"main_dy"};
    for (std::string path : backgroundFilesPaths) {
        const size_t slash = path.find_last_of("/\\");
        if (slash != std::string::npos) path.erase(0, slash + 1);
        const std::string suffix = "_xrootd_files.txt";
        if (path.size() >= suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0)
            path.erase(path.size() - suffix.size());
        sourceNames.push_back(path);
    }
    if (mcScales.size() != sourceNames.size())
        throw std::runtime_error("MC comparison scales do not match the source list");

    // Category 0 = predicted non-DY; category 1 = predicted DY.
    std::vector<std::shared_ptr<IndexSet>> mcSets{
        std::make_shared<IndexSet>(mcRejectedIndices.begin(), mcRejectedIndices.end()),
        mcSelectedIndices
    };
    std::vector<std::shared_ptr<IndexSet>> realSets{
        std::make_shared<IndexSet>(), std::make_shared<IndexSet>()
    };
    for (const auto& event : realPrediction)
        realSets[event.predictedDy ? 1 : 0]->insert(event.index);

    auto prepare = [](ROOT::RDF::RNode df) {
        auto valid = df.Filter([](const ROOT::VecOps::RVec<float>& pt,
                                 const ROOT::VecOps::RVec<float>& eta,
                                 const ROOT::VecOps::RVec<float>& phi) {
            return pt.size() >= 2 && pt.size() == eta.size() && pt.size() == phi.size();
        }, {"Muon_pt", "Muon_eta", "Muon_phi"});

        // Use the same comparison preselection for every MC source and real data.
        return makeMuonAndDimuonKinematicsDataFrame(HLT_IsoMu24_pT_n_filter(valid));
    };

    auto mc = prepare(mcDf).Define("BdtComparisonWeight",
        [mcScales](Float_t weight, UInt_t source) {
            return static_cast<double>(weight) * mcScales.at(source - 1);
        }, {"genWeight", "FILE_CLASSIFICATOR"})
        .Filter([](double weight) { return std::isfinite(weight); }, {"BdtComparisonWeight"});
    auto data = prepare(realDf);

    auto select = [](ROOT::RDF::RNode df, std::shared_ptr<IndexSet> indices) {
        return df.Filter([indices](ULong64_t index) {
            return indices->find(index) != indices->end();
        }, {"Index"});
    };

    std::vector<Plot> plots;
    std::vector<ROOT::RDF::RResultHandle> handles;
    for (int category = 0; category < 2; ++category) {
        auto selectedMc = select(mc, mcSets[category]);
        auto selectedData = select(data, realSets[category]);
        const std::string prefix = modelTag +
            (category ? "_positive_comparison_" : "_negative_comparison_");
        const std::string modelTitle = modelTag == "nn" ? "NN" : "BDT";
        const std::string title = modelTitle + (category ? " predicted DY" : " predicted non-DY");

        for (const auto& spec : specs) {
            const std::string name = prefix + spec.name;
            plots.push_back({name, title, spec.axis,
                selectedData.Histo1D({(name + "_data").c_str(), "", 100, spec.min, spec.max}, spec.name), {}});
            auto& plot = plots.back();
            handles.emplace_back(plot.data);

            for (size_t source = 0; source < sourceNames.size(); ++source) {
                auto sourceDf = selectedMc.Filter(
                    [id = static_cast<UInt_t>(source + 1)](UInt_t value) { return value == id; },
                    {"FILE_CLASSIFICATOR"});
                const std::string histName = name + "_mc_" + std::to_string(source);
                plot.mc.emplace_back(sourceDf.Histo1D(
                    {histName.c_str(), "", 100, spec.min, spec.max}, spec.name, "BdtComparisonWeight"));
                handles.emplace_back(plot.mc.back());
            }
        }
    }

    ROOT::RDF::RunGraphs(handles);
    gSystem->mkdir("Images", true);

    for (auto& plot : plots) {
        TH1D& observed = *plot.data;
        observed.SetStats(false);
        observed.SetMarkerStyle(20);
        observed.SetMarkerSize(0.7);
        observed.SetLineColor(kBlack);
        observed.SetMarkerColor(kBlack);

        TH1D total(observed);
        total.SetName((plot.name + "_total").c_str());
        total.SetDirectory(nullptr);
        total.Reset();

        bool negativeBins = false;
        for (auto& hist : plot.mc) {
            total.Add(hist.GetPtr());
            negativeBins |= hist->GetMinimum() < 0.0;
        }

        TCanvas canvas((plot.name + "_canvas").c_str(), "", 1200, 1000);
        TPad upper((plot.name + "_upper").c_str(), "", 0, 0.30, 1, 1);
        TPad lower((plot.name + "_lower").c_str(), "", 0, 0, 1, 0.30);
        for (TPad* pad : {&upper, &lower}) {
            pad->SetLeftMargin(0.12); pad->SetRightMargin(0.25);
            pad->SetTicks(1, 1);
        }
        upper.SetTopMargin(0.07); upper.SetBottomMargin(0.02);
        lower.SetTopMargin(0.03); lower.SetBottomMargin(0.34);
        upper.Draw(); lower.Draw(); upper.cd();

        THStack stack((plot.name + "_stack").c_str(), (plot.title + ";;Events / bin").c_str());
        TLegend legend(0.77, 0.43, 0.99, 0.92);
        legend.SetBorderSize(0); legend.SetFillStyle(0); legend.SetTextSize(0.028);

        double minY = 0.0, maxY = 1.0;
        const int paletteSize = std::max(1, TColor::GetNumberOfColors());
        for (size_t source = 0; source < plot.mc.size(); ++source) {
            TH1D* hist = plot.mc[source].GetPtr();
            const int color = TColor::GetColorPalette(
                static_cast<int>(source * (paletteSize - 1) / std::max<size_t>(1, plot.mc.size() - 1)));
            hist->SetStats(false); hist->SetLineColor(color); hist->SetLineWidth(2);
            hist->SetFillColor(color); hist->SetFillStyle(negativeBins ? 0 : 1001);
            stack.Add(hist);
            legend.AddEntry(hist, sourceNames[source].c_str(), negativeBins ? "l" : "f");
            if (negativeBins) {
                minY = std::min(minY, hist->GetMinimum());
                maxY = std::max(maxY, hist->GetMaximum());
            }
        }

        for (int bin = 1; bin <= observed.GetNbinsX(); ++bin) {
            minY = std::min(minY, total.GetBinContent(bin) - total.GetBinError(bin));
            maxY = std::max({maxY, observed.GetBinContent(bin) + observed.GetBinError(bin),
                            total.GetBinContent(bin) + total.GetBinError(bin)});
        }
        stack.SetMinimum(minY < 0.0 ? minY * 1.2 : 0.0);
        stack.SetMaximum(maxY * 1.25);
        stack.Draw(negativeBins ? "NOSTACK HIST" : "HIST");
        stack.GetXaxis()->SetLabelSize(0);
        stack.GetXaxis()->SetTitleSize(0);
        stack.GetYaxis()->SetTitleOffset(1.35);

        total.SetFillStyle(0); total.SetLineColor(kBlack); total.SetLineWidth(2);
        total.Draw("HIST SAME");
        observed.Draw("E1 SAME");
        legend.AddEntry(&total, "Total MC", "l");
        legend.AddEntry(&observed, "Real data", "lep");
        legend.Draw();

        lower.cd();
        TGraphErrors ratio;
        ratio.SetName((plot.name + "_ratio").c_str());
        ratio.SetMarkerStyle(20); ratio.SetMarkerSize(0.6);
        ratio.SetLineColor(kBlack); ratio.SetMarkerColor(kBlack);
        double minRatio = 0.0, maxRatio = 2.0;

        for (int bin = 1; bin <= observed.GetNbinsX(); ++bin) {
            const double d = observed.GetBinContent(bin), m = total.GetBinContent(bin);
            if (d <= 0.0) continue;
            const double value = m / d;
            const double error = std::hypot(total.GetBinError(bin) / d,
                                           m * observed.GetBinError(bin) / (d * d));
            const int point = ratio.GetN();
            ratio.SetPoint(point, observed.GetBinCenter(bin), value);
            ratio.SetPointError(point, 0.0, error);
            minRatio = std::min(minRatio, value - error);
            maxRatio = std::max(maxRatio, value + error);
        }

        TH1D frame(total);
        frame.SetName((plot.name + "_ratio_frame").c_str());
        frame.SetDirectory(nullptr); frame.Reset(); frame.SetStats(false);
        frame.SetTitle((";" + plot.axis + ";MC / Data").c_str());
        frame.SetMinimum(0.0);
        frame.SetMaximum(2.5);
        frame.GetYaxis()->SetNdivisions(505);
        frame.GetYaxis()->SetTitleSize(0.10); frame.GetYaxis()->SetTitleOffset(0.55);
        frame.GetYaxis()->SetLabelSize(0.085);
        frame.GetXaxis()->SetTitleSize(0.11); frame.GetXaxis()->SetLabelSize(0.095);
        frame.Draw("AXIS");

        TLine unity(frame.GetXaxis()->GetXmin(), 1.0, frame.GetXaxis()->GetXmax(), 1.0);
        unity.SetLineStyle(2); unity.SetLineColor(kGray + 2); unity.Draw();
        ratio.Draw("P SAME");

        const std::string file = "Images/" + plot.name + ".png";
        canvas.SaveAs(file.c_str());
        logValue(modelTag == "nn" ? "NN comparison saved" : "BDT comparison saved", file);

        if (plot.name.find("_Dimuon_mass") != std::string::npos) {
            double minPositive = std::numeric_limits<double>::infinity();
            auto scanPositiveBins = [&minPositive](const TH1D& hist) {
                for (int bin = 1; bin <= hist.GetNbinsX(); ++bin) {
                    const double value = hist.GetBinContent(bin);
                    if (std::isfinite(value) && value > 0.0)
                        minPositive = std::min(minPositive, value);
                }
            };

            scanPositiveBins(observed);
            scanPositiveBins(total);
            for (auto& hist : plot.mc) scanPositiveBins(*hist.GetPtr());

            if (std::isfinite(minPositive)) {
                upper.cd();
                upper.SetLogy();
                stack.SetMinimum(minPositive * 0.5);
                stack.SetMaximum(std::max(maxY * 5.0, minPositive * 10.0));
                upper.Modified();
                upper.Update();

                const std::string logFile = "Images/" + plot.name + "_log.png";
                canvas.SaveAs(logFile.c_str());
                logValue(modelTag == "nn" ? "NN comparison saved" : "BDT comparison saved", logFile);
                if (negativeBins)
                    logLine(plot.name + ": non-positive MC bins are not visible on the log scale.");
            }
        }
        logValue(plot.name + " data yield", observed.Integral(0, observed.GetNbinsX() + 1));
        logValue(plot.name + " MC yield", total.Integral(0, total.GetNbinsX() + 1));
        if (negativeBins) logLine(plot.name + ": negative MC bins; sources drawn as unstacked lines.");
    }
}


struct EvaluationPropertyBins {
    std::string name, axis;
    double min = 0.0, max = 0.0;
    std::vector<std::array<double, 100>> sources;
    std::array<std::array<double, 100>, 4> outcomes{}; // TP, TN, FP, FN
};

void SaveEvaluationPropertyPlot(
    const EvaluationPropertyBins& data,
    const std::vector<std::string>& sourceNames,
    const std::string& modelTag, int view)
{
    const char* suffix[] = {"accuracy_precision", "tp", "tn_fp_fn"};
    const char* description[] = {"accuracy and precision", "true positives", "TN / FP / FN"};
    const char* labels[3][3] = {
        {"Accuracy", "Precision", ""},
        {"True positive", "", ""},
        {"True negative", "False positive", "False negative"}
    };
    const int lineColors[3][3] = {
        {kAzure + 1, kRed + 1, kBlack},
        {kGreen + 2, kBlack, kBlack},
        {kAzure + 1, kRed + 1, kOrange + 7}
    };
    const int curveCount[] = {2, 1, 3};
    const std::string shortName = data.name == "Dimuon_mass" ? "mass" : data.name;
    const std::string base = modelTag + "_" + shortName + "_by_source_" + suffix[view];
    const std::string model = modelTag == "bdt" ? "BDT" : "NN";
    const double width = (data.max - data.min) / 100.0;

    TCanvas canvas((base + "_canvas").c_str(), "", 1250, 900);
    TPad upper((base + "_upper").c_str(), "", 0, 0.32, 1, 1);
    TPad lower((base + "_lower").c_str(), "", 0, 0, 1, 0.32);
    for (TPad* pad : {&upper, &lower}) {
        pad->SetLeftMargin(0.12); pad->SetRightMargin(0.24); pad->SetTicks(1, 1);
    }
    upper.SetBottomMargin(0.03); lower.SetTopMargin(0.03); lower.SetBottomMargin(0.32);
    upper.Draw(); lower.Draw(); upper.cd();

    const std::string title = model + " " + data.axis + " by source and " +
                              description[view] + ";;Events / bin";
    THStack stack((base + "_stack").c_str(), title.c_str());
    TLegend sourceLegend(0.78, 0.40, 0.99, 0.92);
    sourceLegend.SetBorderSize(0); sourceLegend.SetTextSize(0.025);
    std::vector<std::unique_ptr<TH1D>> hists;
    const int paletteSize = std::max(1, TColor::GetNumberOfColors());
    double maxEvents = 1.0;

    for (size_t s = 0; s < sourceNames.size(); ++s) {
        auto hist = std::make_unique<TH1D>(
            (base + "_source_" + std::to_string(s)).c_str(), "",
            100, data.min, data.max);
        const int color = TColor::GetColorPalette(static_cast<int>(
            s * (paletteSize - 1) / std::max<size_t>(1, sourceNames.size() - 1)));
        hist->SetDirectory(nullptr); hist->SetStats(false);
        hist->SetFillColor(color); hist->SetLineColor(color); hist->SetLineWidth(2);
        for (int bin = 0; bin < 100; ++bin)
            hist->SetBinContent(bin + 1, data.sources[s][bin]);
        stack.Add(hist.get());
        sourceLegend.AddEntry(hist.get(), sourceNames[s].c_str(), "f");
        hists.push_back(std::move(hist));
    }
    for (int bin = 0; bin < 100; ++bin) {
        double total = 0.0;
        for (const auto& source : data.sources) total += source[bin];
        maxEvents = std::max(maxEvents, total);
    }
    stack.SetMinimum(0.0); stack.SetMaximum(maxEvents * 1.2);
    stack.Draw("HIST"); stack.GetXaxis()->SetLabelSize(0);
    sourceLegend.Draw();

    lower.cd();
    const std::string yTitle = view == 0 ? "Fraction" :
                               view == 1 ? "True positives / bin" : "Events / bin";
    const std::string frameTitle = ";" + data.axis + ";" + yTitle;
    TH1D frame((base + "_frame").c_str(), frameTitle.c_str(),
               100, data.min, data.max);
    frame.SetDirectory(nullptr); frame.SetStats(false);
    double maxLower = 1.0;
    if (view != 0) {
        const int first = view == 1 ? 0 : 1;
        const int last = view == 1 ? 0 : 3;
        for (int kind = first; kind <= last; ++kind)
            for (double value : data.outcomes[kind])
                maxLower = std::max(maxLower, value);
    }
    frame.SetMinimum(0.0); frame.SetMaximum(view == 0 ? 1.05 : maxLower * 1.15);
    frame.GetYaxis()->SetTitleSize(0.10); frame.GetYaxis()->SetTitleOffset(0.55);
    frame.GetYaxis()->SetLabelSize(0.085);
    frame.GetXaxis()->SetTitleSize(0.11); frame.GetXaxis()->SetLabelSize(0.095);
    frame.Draw("AXIS");

    TGraph graphs[3];
    TLegend metricLegend(0.78, view == 2 ? 0.53 : 0.65, 0.99, 0.92);
    metricLegend.SetBorderSize(0); metricLegend.SetTextSize(0.075);
    for (int curve = 0; curve < curveCount[view]; ++curve) {
        for (int bin = 0; bin < 100; ++bin) {
            const double tp = data.outcomes[0][bin], tn = data.outcomes[1][bin];
            const double fp = data.outcomes[2][bin], fn = data.outcomes[3][bin];
            const double total = tp + tn + fp + fn;
            const double value = view == 0
                ? (curve == 0 ? (total > 0 ? (tp + tn) / total : 0.0)
                              : (tp + fp > 0 ? tp / (tp + fp) : 0.0))
                : data.outcomes[view == 1 ? 0 : curve + 1][bin];
            graphs[curve].SetPoint(bin, data.min + (bin + 0.5) * width, value);
        }
        graphs[curve].SetLineColor(lineColors[view][curve]);
        graphs[curve].SetLineWidth(2); graphs[curve].Draw("L SAME");
        metricLegend.AddEntry(&graphs[curve], labels[view][curve], "l");
    }
    metricLegend.Draw();

    gSystem->mkdir("Images", true);
    const std::string file = "Images/" + base + ".png";
    canvas.SaveAs(file.c_str());
    logValue("Evaluation property plot saved", file);
}

void CreateEvaluationPropertyPlots(
    ROOT::RDF::RNode evaluationDf,
    const std::shared_ptr<std::unordered_set<ULong64_t>>& selectedIndices,
    const std::vector<ULong64_t>& rejectedIndices,
    const std::vector<std::string>& backgroundFilesPaths,
    const std::string& modelTag)
{
    if (modelTag != "bdt" && modelTag != "nn")
        throw std::runtime_error("Evaluation plot model must be bdt or nn");

    struct Spec { const char* name; const char* axis; double min, max; };
    const Spec specs[] = {
        {"LeadingMuon_pt",     "Leading muon p_{T} [GeV]",    0, 140},
        {"LeadingMuon_eta",    "Leading muon #eta",         -2.4, 2.4},
        {"LeadingMuon_phi",    "Leading muon #phi [rad]",   -3.2, 3.2},
        {"SubleadingMuon_pt",  "Subleading muon p_{T} [GeV]", 0, 140},
        {"SubleadingMuon_eta", "Subleading muon #eta",      -2.4, 2.4},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]", -3.2, 3.2},
        {"Dimuon_mass",        "Dimuon mass [GeV]",          50, 150},
        {"Dimuon_pt",          "Dimuon p_{T} [GeV]",           0, 200},
        {"Dimuon_rapidity",    "Dimuon rapidity",             -3, 3},
        {"Dimuon_phi",         "Dimuon #phi [rad]",          -3.2, 3.2}
    };

    std::vector<std::string> sourceNames{"main_dy"};
    for (std::string path : backgroundFilesPaths) {
        const size_t slash = path.find_last_of("/\\");
        if (slash != std::string::npos) path.erase(0, slash + 1);
        const std::string suffix = "_xrootd_files.txt";
        if (path.size() >= suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0)
            path.erase(path.size() - suffix.size());
        sourceNames.push_back(path);
    }

    std::vector<EvaluationPropertyBins> plots;
    for (const auto& spec : specs) {
        plots.emplace_back();
        auto& plot = plots.back();
        plot.name = spec.name; plot.axis = spec.axis;
        plot.min = spec.min; plot.max = spec.max;
        plot.sources.resize(sourceNames.size());
    }

    const std::unordered_set<ULong64_t> rejected(rejectedIndices.begin(), rejectedIndices.end());
    std::mutex countsMutex;
    auto prepared = makeMuonAndDimuonKinematicsDataFrame(evaluationDf);
    prepared.Foreach(
        [&](ULong64_t index, UInt_t source, bool truth,
            float leadPt, float leadEta, float leadPhi,
            float subPt, float subEta, float subPhi,
            float mass, float dimuonPt, float rapidity, float dimuonPhi) {
            const bool predictedDy = selectedIndices->count(index) != 0;
            if (!predictedDy && rejected.count(index) == 0) return;
            if (source < 1 || static_cast<size_t>(source) > sourceNames.size())
                throw std::runtime_error("Unknown MC source in evaluation plot");

            const std::array<float, 10> values{
                leadPt, leadEta, leadPhi, subPt, subEta, subPhi,
                mass, dimuonPt, rapidity, dimuonPhi
            };
            const int kind = truth ? (predictedDy ? 0 : 3) : (predictedDy ? 2 : 1);
            std::lock_guard<std::mutex> lock(countsMutex);
            for (size_t i = 0; i < plots.size(); ++i) {
                const auto& plot = plots[i];
                const double value = values[i];
                if (!std::isfinite(value) || value < plot.min || value >= plot.max)
                    continue;
                const int bin = static_cast<int>((value - plot.min) * 100.0 /
                                                 (plot.max - plot.min));
                if (bin < 0 || bin >= 100) continue;
                ++plots[i].sources[source - 1][bin];
                ++plots[i].outcomes[kind][bin];
            }
        },
        {"Index", "FILE_CLASSIFICATOR", "IsDyProcess",
         "LeadingMuon_pt", "LeadingMuon_eta", "LeadingMuon_phi",
         "SubleadingMuon_pt", "SubleadingMuon_eta", "SubleadingMuon_phi",
         "Dimuon_mass", "Dimuon_pt", "Dimuon_rapidity", "Dimuon_phi"});

    for (const auto& plot : plots)
        for (int view = 0; view < 3; ++view)
            SaveEvaluationPropertyPlot(plot, sourceNames, modelTag, view);
}


PredictionResult evaluateDrellYanBdt(
    const std::vector<std::string>& features,
    ROOT::RDF::RNode testingDf,
    ROOT::RDF::RNode realDataDf,
    const std::string& weightsFile,
    const std::string& methodName,
    double decisionThreshold,
    double evaluationUsagePercentage,
    double histogramUsagePercentage,
    double falseHistogramUsagePercentage,
    unsigned randomSeed,
    const std::vector<std::string>& backgroundFilesPaths,
    const std::vector<double>& mcScales)
{
    std::cout << "evaluateDrellYanBdt Start\n";
    std::cout << "Features: " << features.size() << "\n";
    std::cout << "Weights file: " << weightsFile << "\n";
    std::cout << "Method: " << methodName << "\n";
    std::cout << "Decision threshold: " << decisionThreshold << "\n";
    std::cout << "Evaluation usage: " << evaluationUsagePercentage << "%\n";
    std::cout << "Histogram usage: " << histogramUsagePercentage << "%\n";

    if (!std::isfinite(evaluationUsagePercentage) || evaluationUsagePercentage <= 0.0 || evaluationUsagePercentage > 100.0)
        throw std::runtime_error("Evaluation usage percentage must be in (0, 100]");

    const ULong64_t keepThreshold =
        static_cast<ULong64_t>(std::llround(evaluationUsagePercentage * 100.0));
    if (keepThreshold == 0)
        throw std::runtime_error("Evaluation usage percentage rounds to zero");

    const auto useEvaluationEvent = [keepThreshold, randomSeed](ULong64_t index) {
        return mix64(index ^ static_cast<ULong64_t>(randomSeed) ^ 0xd1b54a32d192ed03ULL)
            % 10000ULL < keepThreshold;
    };

    auto evaluationDf = testingDf.Filter(useEvaluationEvent, {"Index"});
    auto realEvaluationDf = realDataDf.Filter(useEvaluationEvent, {"Index"});

    if (histogramUsagePercentage <= 0.0 || histogramUsagePercentage > 100.0)
        throw std::runtime_error("Histogram usage percentage must be in (0, 100]");

    if (falseHistogramUsagePercentage < 0.0 || falseHistogramUsagePercentage > 100.0)
        throw std::runtime_error("Non-DY histogram usage percentage must be in [0, 100]");


    auto testingCount = testingDf.Count();
    auto testingDyCount = testingDf.Filter([](bool isDy) { return isDy; }, {"IsDyProcess"}).Count();

    std::vector<ROOT::RDF::RResultHandle> countHandles = {testingCount, testingDyCount};
    ROOT::RDF::RunGraphs(countHandles);

    const double dyPercentage = *testingCount > 0 ? 100.0 * static_cast<double>(*testingDyCount) / static_cast<double>(*testingCount) : 0.0;

    std::cout << "Testing dataframe events: " << *testingCount << "\n";
    std::cout << "Testing dataframe DY events: " << *testingDyCount << "\n";
    std::cout << "DY events in testing dataframe: " << dyPercentage << "%\n";

    logValue("Testing dataframe events", *testingCount);
    logValue("Testing dataframe DY events", *testingDyCount);
    logValue("Testing dataframe DY [%]", dyPercentage);


    for (const auto& feature : features)
        if (!evaluationDf.HasColumn(feature))
            throw std::runtime_error("Missing testing feature: " + feature);

    if (!evaluationDf.HasColumn("IsDyProcess"))
        throw std::runtime_error("Testing dataframe is missing IsDyProcess");

    PredictionResult mcPrediction = RunMcDrellYanBdtPrediction(features, evaluationDf, weightsFile, methodName, decisionThreshold);

    std::cout << "Evaluated events: " << mcPrediction.evaluatedEvents << "\n";
    std::cout << "Model-selected DY events: " << mcPrediction.selectedIndices->size() << "\n";
    std::cout << "TP=" << mcPrediction.truePositive << " TN=" << mcPrediction.trueNegative << " FP=" << mcPrediction.falsePositive << " FN=" << mcPrediction.falseNegative << "\n";

    const double total = mcPrediction.truePositive + mcPrediction.trueNegative + mcPrediction.falsePositive + mcPrediction.falseNegative;
    const double accuracy = total > 0.0 ? (mcPrediction.truePositive + mcPrediction.trueNegative) / total : 0.0;
    const double precision = mcPrediction.truePositive + mcPrediction.falsePositive > 0.0 ? mcPrediction.truePositive / (mcPrediction.truePositive + mcPrediction.falsePositive) : 0.0;
    const double recall = mcPrediction.truePositive + mcPrediction.falseNegative > 0.0 ? mcPrediction.truePositive / (mcPrediction.truePositive + mcPrediction.falseNegative) : 0.0;
    const double specificity = mcPrediction.trueNegative + mcPrediction.falsePositive > 0.0 ? mcPrediction.trueNegative / (mcPrediction.trueNegative + mcPrediction.falsePositive) : 0.0;
    const double f1 = precision + recall > 0.0 ? 2.0 * precision * recall / (precision + recall) : 0.0;
    const double significance = mcPrediction.truePositive + mcPrediction.falsePositive > 0.0 ? mcPrediction.truePositive / std::sqrt(mcPrediction.truePositive + mcPrediction.falsePositive) : 0.0;

    std::sort(mcPrediction.scoredEvents.begin(), mcPrediction.scoredEvents.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    double totalSignal = 0.0, totalBackground = 0.0;

    for (const auto& event : mcPrediction.scoredEvents)
        event.second ? ++totalSignal : ++totalBackground;

    double auc = std::numeric_limits<double>::quiet_NaN();

    if (totalSignal > 0.0 && totalBackground > 0.0) {
        double cumulativeSignal = 0.0, cumulativeBackground = 0.0;
        double previousTpr = 0.0, previousFpr = 0.0, area = 0.0;

        for (size_t i = 0; i < mcPrediction.scoredEvents.size();) {
            size_t j = i;
            double groupSignal = 0.0, groupBackground = 0.0;

            while (j < mcPrediction.scoredEvents.size() &&
                   mcPrediction.scoredEvents[j].first == mcPrediction.scoredEvents[i].first) {
                mcPrediction.scoredEvents[j].second ? ++groupSignal : ++groupBackground;
                ++j;
            }

            cumulativeSignal += groupSignal;
            cumulativeBackground += groupBackground;

            const double tpr = cumulativeSignal / totalSignal;
            const double fpr = cumulativeBackground / totalBackground;

            area += (fpr - previousFpr) * (tpr + previousTpr) * 0.5;
            previousTpr = tpr;
            previousFpr = fpr;
            i = j;
        }

        auc = area;
    }

    std::cout << "Accuracy: " << accuracy << "\n";
    std::cout << "Precision: " << precision << "\n";
    std::cout << "Recall: " << recall << "\n";
    std::cout << "Background rejection: " << specificity << "\n";
    std::cout << "F1: " << f1 << "\n";
    std::cout << "ROC AUC: " << auc << "\n";
    std::cout << "S/sqrt(S+B): " << significance << "\n";

    logLine("");
    logLine("--- BDT evaluation ---");
    logValue("Evaluated events", mcPrediction.evaluatedEvents);
    logValue("Model selected events", mcPrediction.selectedIndices->size());
    logValue("Decision threshold", decisionThreshold);
    logValue("True positives", mcPrediction.truePositive);
    logValue("True negatives", mcPrediction.trueNegative);
    logValue("False positives", mcPrediction.falsePositive);
    logValue("False negatives", mcPrediction.falseNegative);
    logValue("Accuracy", accuracy);
    logValue("PRECISION", precision);
    logValue("Recall", recall);
    logValue("Background rejection", specificity);
    logValue("F1", f1);
    logValue("ROC AUC", auc);
    logValue("S/sqrt(S+B)", significance);

    const ULong64_t histogramKeepThreshold =
        static_cast<ULong64_t>(std::llround(histogramUsagePercentage * 100.0));

    auto histogramDf = evaluationDf.Filter(
        [histogramKeepThreshold, randomSeed](ULong64_t index) {
            return (index * 3571ULL + randomSeed) % 10000ULL < histogramKeepThreshold;
        }, {"Index"});

    // CreateBdtPredictionHistograms(histogramDf, mcPrediction.selectedIndices);//Model predicted as true DY
    // CreateBdtFalseHistograms(evaluationDf, mcPrediction.rejectedIndices, mcPrediction.trueNegative, mcPrediction.falseNegative, falseHistogramUsagePercentage, randomSeed); //Model predicted as false DY
    // CreateBdtDifferenceHistograms(histogramDf, mcPrediction.selectedIndices);
    // CreateBackgroundPredictionHistograms(testingDf, mcPrediction.selectedIndices, backgroundFilesPaths);
    // CreateBdtPositiveSourceHistograms(evaluationDf, mcPrediction.selectedIndices, backgroundFilesPaths);
    // CreateBdtRejectedSourceHistograms(evaluationDf, mcPrediction.rejectedIndices, backgroundFilesPaths);
    // CreateEvaluationDataHistograms(testingDf);

    //REAL DATA PREDICTION
    // auto realDataPrediction = RunRealDataDrellYanBdtPrediction(features, realEvaluationDf, weightsFile, methodName, decisionThreshold);

    //     CreateBdtRealDataMcComparisonHistograms(evaluationDf,
    //         realEvaluationDf,
    //         mcPrediction.selectedIndices,
    //         mcPrediction.rejectedIndices,
    //         realDataPrediction,
    //         mcScales,
    //         backgroundFilesPaths);

    // {
    //     const size_t total = realDataPrediction.size();
    //     size_t selected = 0;
    //     for (const auto& event : realDataPrediction) selected += event.predictedDy;

    //     logLine("\n--- REAL-DATA BDT PREDICTION ---");
    //     logValue("Real-data events predicted", total);
    //     logValue("Real-data predicted DY", selected);
    //     logValue("Real-data predicted non-DY", total - selected);
    // }

    // CreateEvaluationPropertyPlots(histogramDf, mcPrediction.selectedIndices, mcPrediction.rejectedIndices, backgroundFilesPaths, "bdt");

    logElapsedTime("BDT evaluation COMPLETE");
    std::cout << "evaluateDrellYanBdt END\n";

    return mcPrediction;
}

struct NnData {
    torch::Tensor inputs, labels;
    std::vector<ULong64_t> indices;
    ULong64_t signalEvents = 0, skippedEvents = 0;
};

std::string getNnFeatureSchema(const std::vector<std::string>& features)
{
    std::string result;
    for (const auto& feature : features) result += feature + "\n";
    return result;
}

NnData loadDrellYanNnData(
    const std::vector<std::string>& features, ROOT::RDF::RNode df,
    const std::string& sampleName)
{
    if (features.empty()) throw std::runtime_error("NN feature list is empty");
    if (!df.HasColumn("IsDyProcess") || !df.HasColumn("Index"))
        throw std::runtime_error(sampleName + " dataframe is missing IsDyProcess or Index");

    std::string expression = "ROOT::VecOps::RVec<float>{";
    for (const auto& feature : features) {
        if (!df.HasColumn(feature))
            throw std::runtime_error("Missing " + sampleName + " feature: " + feature);
        expression += "static_cast<float>(" + feature + "),";
    }
    expression += "(IsDyProcess ? 1.f : 0.f)}";

    std::string rowColumn = "DrellYanNnInputRow";
    while (df.HasColumn(rowColumn)) rowColumn += "_";
    std::string indexedRowColumn = rowColumn + "WithIndex";
    while (df.HasColumn(indexedRowColumn)) indexedRowColumn += "_";

    using IndexedRow = std::pair<ROOT::VecOps::RVec<float>, ULong64_t>;
    auto rowsResult = df.Define(rowColumn, expression)
        .Define(indexedRowColumn,
            [](const ROOT::VecOps::RVec<float>& row, ULong64_t index) {
                return IndexedRow{row, index};
            }, {rowColumn, "Index"})
        .Take<IndexedRow>(indexedRowColumn);
    const auto& rows = *rowsResult;

    const int64_t numberOfFeatures = static_cast<int64_t>(features.size());
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);

    NnData result;
    result.inputs = torch::empty({static_cast<int64_t>(rows.size()), numberOfFeatures}, options);
    result.labels = torch::empty({static_cast<int64_t>(rows.size()), 1}, options);
    result.indices.reserve(rows.size());

    auto inputs = result.inputs.accessor<float, 2>();
    auto labels = result.labels.accessor<float, 2>();
    int64_t validRows = 0;

    for (const auto& indexedRow : rows) {
        const auto& row = indexedRow.first;
        if (!std::all_of(row.begin(), row.end(), [](float value) { return std::isfinite(value); })) {
            ++result.skippedEvents;
            continue;
        }

        for (int64_t i = 0; i < numberOfFeatures; ++i) inputs[validRows][i] = row[i];
        labels[validRows][0] = row[numberOfFeatures];
        result.indices.push_back(indexedRow.second);
        if (row[numberOfFeatures] > 0.5f) ++result.signalEvents;
        ++validRows;
    }

    result.inputs = result.inputs.narrow(0, 0, validRows);
    result.labels = result.labels.narrow(0, 0, validRows);

    logValue(sampleName + " input events", rows.size());
    logValue(sampleName + " valid events", validRows);
    logValue(sampleName + " skipped non-finite events", result.skippedEvents);
    logValue(sampleName + " signal", result.signalEvents);
    logValue(sampleName + " background", static_cast<ULong64_t>(validRows) - result.signalEvents);

    if (validRows == 0) throw std::runtime_error(sampleName + " sample contains no valid NN events");
    return result;
}

struct DrellYanNnImpl : torch::nn::Module {
    torch::nn::Sequential network;
    torch::Tensor inputMean, inputScale;

    DrellYanNnImpl(int64_t numberOfFeatures, const std::vector<int64_t>& hiddenLayers,
                  double dropoutProbability)
    {
        if (numberOfFeatures <= 0 || hiddenLayers.empty())
            throw std::runtime_error("NN requires input features and at least one hidden layer");
        if (!std::isfinite(dropoutProbability) || dropoutProbability < 0.0 || dropoutProbability >= 1.0)
            throw std::runtime_error("NN dropout probability must be in [0, 1)");

        int64_t previousSize = numberOfFeatures;
        for (const int64_t layerSize : hiddenLayers) {
            if (layerSize <= 0) throw std::runtime_error("NN hidden layer sizes must be positive");
            network->push_back(torch::nn::Linear(previousSize, layerSize));
            network->push_back(torch::nn::ReLU());
            network->push_back(torch::nn::Dropout(dropoutProbability));
            previousSize = layerSize;
        }

        //Return one logit; sigmoid is applied when calculating prediction probabilities.
        network->push_back(torch::nn::Linear(previousSize, 1));
        register_module("network", network);

        inputMean = register_buffer("input_mean", torch::zeros({numberOfFeatures}, torch::kFloat64));
        inputScale = register_buffer("input_scale", torch::ones({numberOfFeatures}, torch::kFloat64));
    }

    torch::Tensor forward(torch::Tensor inputs)
    {
        auto normalized = ((inputs.to(torch::kFloat64) - inputMean) / inputScale).to(torch::kFloat32);
        return network->forward(normalized);
    }
};
TORCH_MODULE(DrellYanNn);

DrellYanNn loadDrellYanNn(
    const std::vector<std::string>& features,
    const std::string& modelFile);

struct NnComparisonSpec {
    const char* name;
    const char* axis;
    double min;
    double max;
    int bins;
    double yMin;
    double yMax;
    bool logScale;
};

struct NnModelOutcomeBins {
    std::string label;
    std::vector<std::array<double, 4>> outcomes; // Per bin: TP, TN, FP, FN
};

struct NnPropertyComparison {
    std::string name, axis;
    double min = 0.0, max = 0.0;
    int bins = 0;
    double yMin = 0.0, yMax = 1.05;
    bool logScale = false;
    std::vector<NnModelOutcomeBins> models;
};

void SaveNnModelComparisonPlot(const NnPropertyComparison& plot)
{
    const std::string base = "NNS_" + plot.name + "_metrics";
    const double width = (plot.max - plot.min) / plot.bins;
    const char* metricNames[] = {"Accuracy", "Precision", "Recall"};
    const double bottoms[] = {0.68, 0.35, 0.00};
    const double tops[] = {1.00, 0.68, 0.35};
    const int palette[] = {kBlue + 1, kRed + 1, kGreen + 2, kOrange + 7,
                           kMagenta + 1, kCyan + 2, kViolet + 1, kGray + 2};
    const size_t paletteSize = sizeof(palette) / sizeof(palette[0]);

    TCanvas canvas((base + "_canvas").c_str(), "", 1250, 1100);
    std::array<std::unique_ptr<TPad>, 3> pads;
    std::array<std::unique_ptr<TH1D>, 3> frames;
    std::array<std::vector<TGraph>, 3> points;
    std::array<std::vector<std::vector<std::unique_ptr<TLine>>>, 3> steps;
    std::array<std::unique_ptr<TLegend>, 3> legends;

    for (int panel = 0; panel < 3; ++panel) {
        pads[panel] = std::make_unique<TPad>(
            (base + "_pad_" + std::to_string(panel)).c_str(), "",
            0, bottoms[panel], 1, tops[panel]);
        pads[panel]->SetLeftMargin(0.12);
        pads[panel]->SetRightMargin(0.38);
        pads[panel]->SetTopMargin(0.07);
        pads[panel]->SetBottomMargin(panel == 2 ? 0.28 : 0.06);
        pads[panel]->SetTicks(1, 1);
        pads[panel]->SetLogy(plot.logScale);
        pads[panel]->Draw();
        pads[panel]->cd();

        const std::string frameTitle =
            ";" + std::string(panel == 2 ? plot.axis : "") + ";" + metricNames[panel];
        frames[panel] = std::make_unique<TH1D>(
            (base + "_frame_" + std::to_string(panel)).c_str(),
            frameTitle.c_str(), plot.bins, plot.min, plot.max);
        frames[panel]->SetDirectory(nullptr);
        frames[panel]->SetStats(false);
        frames[panel]->SetMinimum(plot.yMin);
        frames[panel]->SetMaximum(plot.yMax);
        frames[panel]->GetYaxis()->SetTitleSize(0.075);
        frames[panel]->GetYaxis()->SetTitleOffset(0.75);
        frames[panel]->GetYaxis()->SetLabelSize(0.065);
        frames[panel]->GetXaxis()->SetTitleSize(0.085);
        frames[panel]->GetXaxis()->SetLabelSize(panel == 2 ? 0.075 : 0.0);
        frames[panel]->Draw("AXIS");

        points[panel].resize(plot.models.size());
        steps[panel].resize(plot.models.size());

        for (size_t model = 0; model < plot.models.size(); ++model) {
            const int color = palette[model % paletteSize];
            steps[panel][model].reserve(plot.bins);

            for (int bin = 0; bin < plot.bins; ++bin) {
                const double tp = plot.models[model].outcomes[bin][0];
                const double tn = plot.models[model].outcomes[bin][1];
                const double fp = plot.models[model].outcomes[bin][2];
                const double fn = plot.models[model].outcomes[bin][3];

                const double denominator = panel == 0 ? tp + tn + fp + fn
                    : panel == 1 ? tp + fp : tp + fn;
                if (denominator == 0.0) continue;

                const double numerator = panel == 0 ? tp + tn : tp;
                const double value = numerator / denominator;
                if (plot.logScale && (value < plot.yMin || value > plot.yMax)) continue;
                const double plottedValue = value;
                const double x1 = plot.min + bin * width;
                const double x2 = x1 + width;

                auto line = std::make_unique<TLine>(x1, plottedValue, x2, plottedValue);
                line->SetLineColor(color);
                line->SetLineWidth(2);
                line->Draw();
                steps[panel][model].push_back(std::move(line));

                points[panel][model].SetPoint(
                    points[panel][model].GetN(), x1 + width * 0.5, plottedValue);
            }

            points[panel][model].SetMarkerColor(color);
            points[panel][model].SetLineColor(color);
            points[panel][model].SetMarkerStyle(20);
            points[panel][model].SetMarkerSize(0.7);
            points[panel][model].Draw("P SAME");
        }
        
        legends[panel] = std::make_unique<TLegend>(0.63, 0.50, 0.98, 0.94);
        legends[panel]->SetBorderSize(0);
        legends[panel]->SetTextSize(0.028);
        for (size_t model = 0; model < plot.models.size(); ++model)
            legends[panel]->AddEntry(
                &points[panel][model], plot.models[model].label.c_str(), "p");
        legends[panel]->Draw();
        canvas.cd();
    }

    gSystem->mkdir("Images", true);
    const std::string file = "Images/" + base + ".png";
    canvas.SaveAs(file.c_str());
    logValue("NN model comparison figure saved", file);
}

void CompareDrellYanNnModels(
    const std::vector<std::string>& features,
    ROOT::RDF::RNode testingDf,
    const std::vector<std::string>& modelFiles,
    double decisionThreshold,
    int64_t batchSize)
{
    if (modelFiles.empty())
        throw std::runtime_error("NN model comparison list is empty");
    if (!std::isfinite(decisionThreshold) ||
        decisionThreshold < 0.0 || decisionThreshold > 1.0 || batchSize <= 0)
        throw std::runtime_error("Invalid NN model comparison threshold or batch size");
    if (!testingDf.HasColumn("Index") || !testingDf.HasColumn("IsDyProcess"))
        throw std::runtime_error("NN comparison dataframe is missing Index or IsDyProcess");

    const NnComparisonSpec specs[] = {
        //property name,        x-axis title,            Xmin, Xmax, Xbins, Ymin, Ymax, UseLogaY
        {"LeadingMuon_pt",     "Leading muon p_{T} [GeV]",       0,   250, 20, 0.1, 1.0, true},
        {"LeadingMuon_eta",    "Leading muon #eta",           -2.4,   2.4, 20, 0.9, 1.0, true},
        {"LeadingMuon_phi",    "Leading muon #phi [rad]",     -3.2,   3.2, 20, 0.9, 1.0, true},
        {"SubleadingMuon_pt",  "Subleading muon p_{T} [GeV]",   0,   250, 20, 0.1, 1.0, true},
        {"SubleadingMuon_eta", "Subleading muon #eta",        -2.4,   2.4, 20, 0.9, 1.0, true},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]",  -3.2,   3.2, 20, 0.9, 1.0, true},
        {"Dimuon_mass",        "Dimuon mass [GeV]",            50, 1000, 20, 0.1, 1.0, true},
        {"Dimuon_pt",          "Dimuon p_{T} [GeV]",            0,   250, 20, 0.1, 1.0, true},
        {"Dimuon_rapidity",    "Dimuon rapidity",              -3,     3, 20, 0.1, 1.0, true},
        {"Dimuon_phi",         "Dimuon #phi [rad]",           -3.2,   3.2, 20, 0.9, 1.0, true}
    };

    using PropertyRow =
        std::pair<ULong64_t, ROOT::VecOps::RVec<float>>;

    auto propertyDf = makeMuonAndDimuonKinematicsDataFrame(testingDf);
    std::string valuesColumn = "NNSComparisonValues";
    while (propertyDf.HasColumn(valuesColumn)) valuesColumn += "_";
    std::string rowColumn = "NNSComparisonRow";
    while (propertyDf.HasColumn(rowColumn) || rowColumn == valuesColumn)
        rowColumn += "_";

    auto propertyRows = propertyDf
        .Define(valuesColumn,
            [](float leadPt, float leadEta, float leadPhi,
               float subPt, float subEta, float subPhi,
               float mass, float dimuonPt, float rapidity, float dimuonPhi) {
                return ROOT::VecOps::RVec<float>{
                    leadPt, leadEta, leadPhi, subPt, subEta, subPhi,
                    mass, dimuonPt, rapidity, dimuonPhi
                };
            },
            {"LeadingMuon_pt", "LeadingMuon_eta", "LeadingMuon_phi",
             "SubleadingMuon_pt", "SubleadingMuon_eta", "SubleadingMuon_phi",
             "Dimuon_mass", "Dimuon_pt", "Dimuon_rapidity", "Dimuon_phi"})
        .Define(rowColumn,
            [](ULong64_t index, const ROOT::VecOps::RVec<float>& values) {
                return PropertyRow{index, values};
            }, {"Index", valuesColumn})
        .Take<PropertyRow>(rowColumn);

    std::unordered_map<ULong64_t, std::array<float, 10>> propertiesByIndex;
    propertiesByIndex.reserve(propertyRows->size());
    for (const auto& row : *propertyRows) {
        if (row.second.size() != 10)
            throw std::runtime_error("Invalid NN comparison property row");
        std::array<float, 10> values{};
        std::copy_n(row.second.begin(), 10, values.begin());
        if (!propertiesByIndex.emplace(row.first, values).second)
            throw std::runtime_error("Duplicate Index in NN comparison dataframe");
    }

    auto testing = loadDrellYanNnData(features, testingDf, "NN model comparison");
    std::vector<NnPropertyComparison> plots;
    plots.reserve(sizeof(specs) / sizeof(specs[0]));

    for (const auto& spec : specs) {
        NnPropertyComparison plot;
        plot.name = spec.name;
        plot.axis = spec.axis;
        plot.min = spec.min;
        plot.max = spec.max;
        plot.bins = spec.bins;
        plot.yMin = spec.yMin;
        plot.yMax = spec.yMax;
        plot.logScale = spec.logScale;

        if (plot.bins <= 0 || plot.max <= plot.min ||
            plot.yMax <= plot.yMin || (plot.logScale && plot.yMin <= 0.0))
            throw std::runtime_error("Invalid NN comparison plot range or bin count");

        for (const auto& modelFile : modelFiles) {
            if (modelFile.empty())
                throw std::runtime_error("NN comparison model path is empty");
            const size_t slash = modelFile.find_last_of("/\\");
            NnModelOutcomeBins modelBins;
            modelBins.label = slash == std::string::npos
                ? modelFile : modelFile.substr(slash + 1);
            modelBins.outcomes.resize(plot.bins);
            plot.models.push_back(std::move(modelBins));
        }
        plots.push_back(std::move(plot));
    }

    torch::NoGradGuard noGrad;
    for (size_t modelIndex = 0; modelIndex < modelFiles.size(); ++modelIndex) {
        auto model = loadDrellYanNn(features, modelFiles[modelIndex]);
        model->eval();

        for (int64_t start = 0; start < testing.inputs.size(0);) {
            const int64_t count =
                std::min(batchSize, testing.inputs.size(0) - start);
            auto labels = testing.labels.narrow(0, start, count);
            auto logits = model->forward(testing.inputs.narrow(0, start, count));
            if (!torch::isfinite(logits).all().item<bool>())
                throw std::runtime_error(
                    "NN comparison produced non-finite logits: " +
                    modelFiles[modelIndex]);

            auto probabilities = torch::sigmoid(logits).contiguous();
            const float* scores = probabilities.data_ptr<float>();
            const float* truth = labels.data_ptr<float>();

            for (int64_t i = 0; i < count; ++i) {
                const ULong64_t index =
                    testing.indices.at(static_cast<size_t>(start + i));
                const auto properties = propertiesByIndex.find(index);
                if (properties == propertiesByIndex.end()) continue;

                const bool isDy = truth[i] > 0.5f;
                const bool predictedDy = scores[i] >= decisionThreshold;
                const int outcome = isDy ? (predictedDy ? 0 : 3)
                                          : (predictedDy ? 2 : 1);

                for (size_t p = 0; p < plots.size(); ++p) {
                    const double value = properties->second[p];
                    if (!std::isfinite(value) ||
                        value < plots[p].min || value >= plots[p].max)
                        continue;
                    const int bin = static_cast<int>(
                        (value - plots[p].min) * plots[p].bins /
                        (plots[p].max - plots[p].min));
                    if (bin >= 0 && bin < plots[p].bins)
                        ++plots[p].models[modelIndex].outcomes[bin][outcome];
                }
            }
            start += count;
        }

        logValue("NN comparison model evaluated", modelFiles[modelIndex]);
    }

    for (const auto& plot : plots) SaveNnModelComparisonPlot(plot);
}


DrellYanNn loadDrellYanNn(
    const std::vector<std::string>& features, const std::string& modelFile)
{
    if (!std::ifstream(modelFile, std::ios::binary))
        throw std::runtime_error("Cannot open NN model: " + modelFile);

    torch::serialize::InputArchive archive, modelArchive;
    archive.load_from(modelFile, torch::Device(torch::kCPU));

    c10::IValue savedFeatures;
    torch::Tensor savedLayers, savedDropout;
    archive.read("features", savedFeatures);
    archive.read("hidden_layers", savedLayers, true);
    archive.read("dropout", savedDropout, true);

    if (savedFeatures.toStringRef() != getNnFeatureSchema(features))
        throw std::runtime_error("NN model and evaluation feature names/order differ");

    savedLayers = savedLayers.contiguous();
    const int64_t* layerSizes = savedLayers.data_ptr<int64_t>();
    std::vector<int64_t> hiddenLayers(layerSizes, layerSizes + savedLayers.numel());

    DrellYanNn model(static_cast<int64_t>(features.size()), hiddenLayers, savedDropout.item<double>());
    archive.read("model", modelArchive);
    model->load(modelArchive);
    model->eval();
    return model;
}


std::vector<RealDataBdtPrediction> RunRealDataDrellYanNnPrediction(
    const std::vector<std::string>& features,
    ROOT::RDF::RNode realDataDf,
    DrellYanNn model,
    double decisionThreshold,
    int64_t batchSize)
{
    if (features.empty() || batchSize <= 0 || !realDataDf.HasColumn("Index"))
        throw std::runtime_error("Invalid NN real-data prediction input");

    std::string expression = "ROOT::VecOps::RVec<float>{";
    for (size_t i = 0; i < features.size(); ++i) {
        if (!realDataDf.HasColumn(features[i]))
            throw std::runtime_error("Missing real-data NN feature: " + features[i]);
        if (i) expression += ", ";
        expression += "static_cast<float>(" + features[i] + ")";
    }
    expression += "}";

    using InputRow = std::pair<ULong64_t, ROOT::VecOps::RVec<float>>;
    auto rowsResult = realDataDf
        .Define("RealDataNnFeatures", expression)
        .Define("RealDataNnRow",
            [](ULong64_t index, const ROOT::VecOps::RVec<float>& values) {
                return InputRow{index, values};
            }, {"Index", "RealDataNnFeatures"})
        .Take<InputRow>("RealDataNnRow");
    const auto& rows = *rowsResult;

    std::vector<RealDataBdtPrediction> result;
    result.reserve(rows.size());
    auto inputs = torch::empty(
        {batchSize, static_cast<int64_t>(features.size())}, torch::kFloat32);
    auto values = inputs.accessor<float, 2>();
    std::vector<ULong64_t> batchIndices;
    batchIndices.reserve(static_cast<size_t>(batchSize));
    ULong64_t skipped = 0;

    torch::NoGradGuard noGrad;
    model->eval();

    auto runBatch = [&]() {
        const int64_t count = static_cast<int64_t>(batchIndices.size());
        if (count == 0) return;

        auto logits = model->forward(inputs.narrow(0, 0, count));
        if (!torch::isfinite(logits).all().item<bool>())
            throw std::runtime_error("NN produced non-finite real-data logits");

        auto probabilities = torch::sigmoid(logits).contiguous();
        const float* scores = probabilities.data_ptr<float>();
        for (int64_t i = 0; i < count; ++i)
            result.push_back({
                batchIndices[static_cast<size_t>(i)],
                scores[i],
                scores[i] >= decisionThreshold
            });
        batchIndices.clear();
    };

    for (const auto& row : rows) {
        if (row.second.size() != features.size())
            throw std::runtime_error("Incorrect NN real-data feature count");
        if (!std::all_of(row.second.begin(), row.second.end(),
                         [](float value) { return std::isfinite(value); })) {
            ++skipped;
            continue;
        }

        const auto slot = static_cast<int64_t>(batchIndices.size());
        for (size_t i = 0; i < features.size(); ++i)
            values[slot][static_cast<int64_t>(i)] = row.second[i];
        batchIndices.push_back(row.first);
        if (static_cast<int64_t>(batchIndices.size()) == batchSize) runBatch();
    }
    runBatch();

    logValue("NN real-data input events", rows.size());
    logValue("NN real-data predicted events", result.size());
    logValue("NN real-data skipped non-finite events", skipped);
    return result;
}


std::string trainDrellYanNn(
    const std::vector<std::string>& features,
    ROOT::RDF::RNode trainingDf,
    ROOT::RDF::RNode testingDf,
    const std::string& modelFile,
    const std::vector<int64_t>& hiddenLayers,
    unsigned numberOfEpochs,
    int64_t batchSize,
    double learningRate,
    double weightDecay,
    bool useSGDOptim,
    bool useMomentumOptim,
    bool useRMSpropOptim,
    bool useAdamOptim,
    bool useAdamWOptim,
    double sgdMomentum,
    double momentumSGDMomentum,
    double rmspropAlpha,
    double rmspropMomentum,
    double adamBeta1,
    double adamBeta2,
    double adamWBeta1,
    double adamWBeta2,
    double dropoutProbability,
    unsigned randomSeed,
    double datasetUsagePercentage,
    unsigned numberOfThreads,
    double decisionThreshold,
    double& trainMaxAccuracy,
    bool useEarlyStopping,
    unsigned earlyStoppingPatience,
    double earlyStoppingMinDelta,
    bool useWeightedBce,
    double positiveClassWeight,
    double negativeClassWeight,
    bool useFocalLoss,
    double focalAlpha,
    double focalGamma)
{
    std::cout << "trainDrellYanNn START\n";
    std::cout << "Features: " << features.size() << "\n";

    if (features.empty() || modelFile.empty())
        throw std::runtime_error("NN features and model file must not be empty");
    if (numberOfEpochs == 0 || batchSize <= 0)
        throw std::runtime_error("NN epochs and batch size must be positive");
    if (!std::isfinite(learningRate) || learningRate <= 0.0)
        throw std::runtime_error("NN learning rate must be positive");
    if (!std::isfinite(weightDecay) || weightDecay < 0.0)
        throw std::runtime_error("NN weight decay must be non-negative");
    if (numberOfThreads == 0 || numberOfThreads > static_cast<unsigned>(std::numeric_limits<int>::max()))
        throw std::runtime_error("Invalid NN thread count");
    if (!std::isfinite(datasetUsagePercentage) || datasetUsagePercentage <= 0.0 || datasetUsagePercentage > 100.0)
        throw std::runtime_error("Dataset usage percentage must be in (0, 100]");
    if (!trainingDf.HasColumn("Index") || !testingDf.HasColumn("Index"))
        throw std::runtime_error("NN training/testing dataframe is missing Index");
    if (!std::isfinite(decisionThreshold) || decisionThreshold < 0.0 || decisionThreshold > 1.0)
        throw std::runtime_error("NN decision threshold must be in [0, 1]");
    if (!std::isfinite(trainMaxAccuracy) || trainMaxAccuracy < 0.0 || trainMaxAccuracy > 1.0)
        throw std::runtime_error("TrainMaxAccuracy must be in [0, 1]");
    if (useEarlyStopping && earlyStoppingPatience == 0)
        throw std::runtime_error("NN early-stopping patience must be positive");
    if (!std::isfinite(earlyStoppingMinDelta) || earlyStoppingMinDelta < 0.0)
        throw std::runtime_error("NN early-stopping minimum delta must be non-negative");
    if (!std::isfinite(positiveClassWeight) || positiveClassWeight <= 0.0 ||
        !std::isfinite(negativeClassWeight) || negativeClassWeight <= 0.0)
        throw std::runtime_error("NN class weights must be finite and positive");
    if (useWeightedBce && useFocalLoss)
        throw std::runtime_error("Enable either weighted BCE or focal loss, not both");
    if (focalAlpha < 0.0 || focalAlpha > 1.0 || focalGamma < 0.0)
        throw std::runtime_error("Focal alpha must be in [0, 1] and focal gamma must be non-negative");
    const int selectedOptimizerCount =
        static_cast<int>(useSGDOptim) + static_cast<int>(useMomentumOptim) +
        static_cast<int>(useRMSpropOptim) + static_cast<int>(useAdamOptim) +
        static_cast<int>(useAdamWOptim);
    if (selectedOptimizerCount != 1)
        throw std::runtime_error("Enable exactly one NN optimizer");

    auto validBeta = [](double value) {
        return std::isfinite(value) && value >= 0.0 && value < 1.0;
    };
    if (!std::isfinite(sgdMomentum) || sgdMomentum < 0.0 || sgdMomentum >= 1.0 ||
        !std::isfinite(momentumSGDMomentum) || momentumSGDMomentum < 0.0 ||
        momentumSGDMomentum >= 1.0 ||
        !std::isfinite(rmspropAlpha) || rmspropAlpha < 0.0 || rmspropAlpha >= 1.0 ||
        !std::isfinite(rmspropMomentum) || rmspropMomentum < 0.0 ||
        !validBeta(adamBeta1) || !validBeta(adamBeta2) ||
        !validBeta(adamWBeta1) || !validBeta(adamWBeta2))
        throw std::runtime_error("Invalid NN optimizer parameter");

    const ULong64_t keepThreshold = static_cast<ULong64_t>(std::llround(datasetUsagePercentage * 100.0));
    if (keepThreshold == 0) throw std::runtime_error("Dataset usage percentage rounds to zero");

    const auto useEvent = [keepThreshold, randomSeed](ULong64_t index) {
        return (index * 7919ULL + randomSeed) % 10000ULL < keepThreshold;
    };

    at::set_num_threads(static_cast<int>(numberOfThreads));
    torch::manual_seed(randomSeed);
    DrellYanNn model(static_cast<int64_t>(features.size()), hiddenLayers, dropoutProbability);

    logLine("\n--- NN TRAINING FEATURES ---");
    logValue("Number of features", features.size());
    for (size_t i = 0; i < features.size(); ++i)
        logValue("Feature " + std::to_string(i + 1), features[i]);

    logLine("\n--- NN TRAINING DATA ---");
    logElapsedTime("NN data loading START");
    auto training = loadDrellYanNnData(features, trainingDf.Filter(useEvent, {"Index"}), "NN training");
    auto testing = loadDrellYanNnData(features, testingDf.Filter(useEvent, {"Index"}), "NN testing");
    logElapsedTime("NN data loading END");

    const int64_t trainingEvents = training.inputs.size(0), testingEvents = testing.inputs.size(0);
    logValue("NN training events total", trainingEvents);
    logValue("NN training true events", training.signalEvents);
    logValue("NN training negative events", trainingEvents - training.signalEvents);
    if (training.signalEvents == 0 || training.signalEvents == static_cast<ULong64_t>(trainingEvents))
        throw std::runtime_error("NN training sample does not contain both classes");
    if (testing.signalEvents == 0 || testing.signalEvents == static_cast<ULong64_t>(testingEvents))
        throw std::runtime_error("NN testing sample does not contain both classes");

    logValue("NN training baseline accuracy (always background)",
             1.0 - static_cast<double>(training.signalEvents) / trainingEvents);
    logValue("NN testing baseline accuracy (always background)",
             1.0 - static_cast<double>(testing.signalEvents) / testingEvents);

    //Fit normalization only on training data. Double precision avoids overflow in variance calculations.
    {
        torch::NoGradGuard noGrad;
        for (int64_t i = 0; i < static_cast<int64_t>(features.size()); ++i) {
            auto column = training.inputs.select(1, i).to(torch::kFloat64);
            model->inputMean.select(0, i).copy_(column.mean());
            model->inputScale.select(0, i).copy_(column.std(false).clamp_min(1e-6));
        }
    }

    const std::string optimizerName =
        useSGDOptim ? "SGD" :
        useMomentumOptim ? "Momentum" :
        useRMSpropOptim ? "RMSprop" :
        useAdamOptim ? "Adam" : "AdamW";

    std::unique_ptr<torch::optim::Optimizer> optimizer;
    if (useSGDOptim) {
        optimizer = std::make_unique<torch::optim::SGD>(
            model->parameters(),
            torch::optim::SGDOptions(learningRate)
                .momentum(sgdMomentum).weight_decay(weightDecay));
    } else if (useMomentumOptim) {
        optimizer = std::make_unique<torch::optim::SGD>(
            model->parameters(),
            torch::optim::SGDOptions(learningRate)
                .momentum(momentumSGDMomentum).weight_decay(weightDecay));
    } else if (useRMSpropOptim) {
        optimizer = std::make_unique<torch::optim::RMSprop>(
            model->parameters(),
            torch::optim::RMSpropOptions(learningRate).alpha(rmspropAlpha)
                .momentum(rmspropMomentum).weight_decay(weightDecay));
    } else if (useAdamOptim) {
        optimizer = std::make_unique<torch::optim::Adam>(
            model->parameters(),
            torch::optim::AdamOptions(learningRate)
                .betas(std::make_tuple(adamBeta1, adamBeta2)).weight_decay(weightDecay));
    } else {
        optimizer = std::make_unique<torch::optim::AdamW>(
            model->parameters(),
            torch::optim::AdamWOptions(learningRate)
                .betas(std::make_tuple(adamWBeta1, adamWBeta2)).weight_decay(weightDecay));
    }
    logValue("NN optimizer", optimizerName);

    auto calculateLoss = [&](const torch::Tensor& logits, const torch::Tensor& labels) {
        if (useFocalLoss) {
            auto bce = torch::nn::functional::binary_cross_entropy_with_logits(
                logits, labels,
                torch::nn::functional::BinaryCrossEntropyWithLogitsFuncOptions()
                    .reduction(torch::kNone));
            auto probabilities = torch::sigmoid(logits);
            auto pT = labels * probabilities + (1.0 - labels) * (1.0 - probabilities);
            auto alphaT = labels * focalAlpha + (1.0 - labels) * (1.0 - focalAlpha);
            return (alphaT * torch::pow(1.0 - pT, focalGamma) * bce).mean();
        }

        if (!useWeightedBce ||
            (positiveClassWeight == 1.0 && negativeClassWeight == 1.0))
            return torch::nn::functional::binary_cross_entropy_with_logits(logits, labels);

        auto classWeights = torch::where(
            labels > 0.5,
            torch::full_like(labels, positiveClassWeight),
            torch::full_like(labels, negativeClassWeight));
        return torch::nn::functional::binary_cross_entropy_with_logits(
            logits, labels,
            torch::nn::functional::BinaryCrossEntropyWithLogitsFuncOptions().weight(classWeights));
    };

        auto calculateTestingMetrics = [&]() {
        torch::NoGradGuard noGrad;
        model->eval();
        double totalLoss = 0.0;
        int64_t truePositive = 0, falsePositive = 0, trueNegative = 0;

        for (int64_t start = 0; start < testingEvents;) {
            const int64_t count = std::min(batchSize, testingEvents - start);
            auto labels = testing.labels.narrow(0, start, count);
            auto logits = model->forward(testing.inputs.narrow(0, start, count));
            const double value = calculateLoss(logits, labels).item<double>();
            if (!std::isfinite(value)) throw std::runtime_error("NN testing loss is non-finite");

            auto predicted = torch::ge(torch::sigmoid(logits), decisionThreshold);
            auto actualPositive = torch::gt(labels, 0.5);
            auto actualNegative = torch::le(labels, 0.5);

            truePositive += torch::logical_and(predicted, actualPositive).sum().item<int64_t>();
            falsePositive += torch::logical_and(predicted, actualNegative).sum().item<int64_t>();
            trueNegative += torch::logical_and(torch::logical_not(predicted), actualNegative)
                                .sum().item<int64_t>();
            totalLoss += value * count;
            start += count;
        }

        const double accuracy =
            static_cast<double>(truePositive + trueNegative) / testingEvents;
        const double precision = truePositive + falsePositive > 0
            ? static_cast<double>(truePositive) / (truePositive + falsePositive) : 0.0;
        return std::make_tuple(totalLoss / testingEvents, accuracy, precision);
    };

    logLine("\n--- NN TRAINING HISTORY ---");
    
    logElapsedTime("NN Training START");

    TGraph trainingLossGraph, testingLossGraph, precisionGraph;

    std::string layerTag;
    std::string lossTag;

    if (useFocalLoss) {
        lossTag = "_FocalAlpha" + std::to_string(focalAlpha) +
                "_Gamma" + std::to_string(focalGamma);
    } else if (useWeightedBce) {
        lossTag = "_WeightedBCE";
    }

    for (size_t i = 0; i < hiddenLayers.size(); ++i) {
        if (i > 0) layerTag += ".";
        layerTag += std::to_string(hiddenLayers[i]);
    }

    auto saveModelCheckpoint = [&](const std::string& outputFile) {
        model->eval();
        torch::serialize::OutputArchive archive, modelArchive;
        model->save(modelArchive);
        archive.write("model", modelArchive);
        archive.write("features", c10::IValue(getNnFeatureSchema(features)));
        archive.write("hidden_layers", torch::tensor(hiddenLayers, torch::kInt64), true);
        archive.write("dropout", torch::tensor(dropoutProbability, torch::kFloat64), true);

        const std::string directory = gSystem->DirName(outputFile.c_str());
        gSystem->mkdir(directory.c_str(), true);
        archive.save_to(outputFile);

        if (!std::ifstream(outputFile, std::ios::binary))
            throw std::runtime_error("NN model was not created: " + outputFile);
        
    };

    double bestValidationLoss = std::numeric_limits<double>::infinity();
    unsigned epochsWithoutImprovement = 0;
    std::vector<torch::Tensor> bestValidationWeights;

    for (unsigned epoch = 0; epoch < numberOfEpochs; ++epoch) {
        model->train();
        auto order = torch::randperm(trainingEvents, torch::TensorOptions().dtype(torch::kInt64));
        double totalLoss = 0.0;

        for (int64_t start = 0; start < trainingEvents;) {
            const int64_t count = std::min(batchSize, trainingEvents - start);
            auto indices = order.narrow(0, start, count);
            auto inputs = training.inputs.index_select(0, indices);
            auto labels = training.labels.index_select(0, indices);

            optimizer->zero_grad();
            auto logits = model->forward(inputs);
            auto loss = calculateLoss(logits, labels);
            const double value = loss.item<double>();

            if (!std::isfinite(value)) throw std::runtime_error("NN training loss is non-finite");
            loss.backward();
            optimizer->step();

            totalLoss += value * count;
            start += count;
        }

        const double trainingLoss = totalLoss / trainingEvents;
        const auto [testingLoss, testingAccuracy, precision] = calculateTestingMetrics();
        trainingLossGraph.SetPoint(epoch, epoch + 1, trainingLoss);
        testingLossGraph.SetPoint(epoch, epoch + 1, testingLoss);
        precisionGraph.SetPoint(epoch, epoch + 1, precision);

        std::cout << "Epoch " << epoch + 1 << "/" << numberOfEpochs
                  << " training loss: " << trainingLoss << " testing loss: " << testingLoss
                  << " testing precision: " << precision 
                  << " testing accuracy: " << testingAccuracy << "\n";
        logValue("NN epoch", epoch + 1);
        logValue("NN mean training batch loss", trainingLoss);
        logValue("NN testing loss", testingLoss);
        logValue("NN testing accuracy", testingAccuracy);
        logValue("NN testing precision", precision);

        if (testingAccuracy > trainMaxAccuracy) {
            trainMaxAccuracy = testingAccuracy;

            const std::string checkpointFile =
                "MlTemp/DrellYan_NN_Optimizer" + optimizerName + "_Layers{" + layerTag +
                "}_Accuracy" + std::to_string(testingAccuracy) + "_Epoch" +
                std::to_string(epoch + 1) + lossTag + ".pt";

            saveModelCheckpoint(checkpointFile);
            logValue("NN record-high accuracy checkpoint", checkpointFile);
            logValue("NN TrainMaxAccuracy", trainMaxAccuracy);
        }

        if (useEarlyStopping) {
            if (testingLoss < bestValidationLoss - earlyStoppingMinDelta) {
                bestValidationLoss = testingLoss;
                epochsWithoutImprovement = 0;
                bestValidationWeights.clear();
                for (const auto& parameter : model->parameters())
                    bestValidationWeights.push_back(parameter.detach().clone());
            } else {
                ++epochsWithoutImprovement;
                logValue("NN epochs without validation-loss improvement", epochsWithoutImprovement);
                if (epochsWithoutImprovement >= earlyStoppingPatience) {
                    logValue("NN early stopping", "Triggered at epoch " + std::to_string(epoch + 1));
                    break;
                }
            }
        }

    }

    if (useEarlyStopping && !bestValidationWeights.empty()) {
        torch::NoGradGuard noGrad;
        auto parameters = model->parameters();
        for (size_t i = 0; i < parameters.size(); ++i)
            parameters[i].copy_(bestValidationWeights[i]);
        logValue("NN restored best validation loss", bestValidationLoss);
    }

    gSystem->mkdir("Images", true);
    TCanvas lossCanvas("nn_loss_canvas", "", 900, 650);
    trainingLossGraph.SetTitle("NN loss by epoch;Epoch;Loss");
    trainingLossGraph.SetLineColor(kBlue);
    testingLossGraph.SetLineColor(kRed);
    trainingLossGraph.Draw("AL");
    testingLossGraph.Draw("L SAME");
    TLegend legend(0.68, 0.75, 0.88, 0.88);
    legend.AddEntry(&trainingLossGraph, "Training", "l");
    legend.AddEntry(&testingLossGraph, "Testing", "l");
    legend.Draw();
    lossCanvas.SaveAs("Images/nn_loss.png");

    TCanvas precisionCanvas("nn_precision_canvas", "", 900, 650);
    precisionGraph.SetTitle("NN testing precision by epoch;Epoch;Precision");
    precisionGraph.Draw("AL");
    precisionCanvas.SaveAs("Images/nn_precision.png");

    logElapsedTime("NN Training END");

    //Save architecture, feature order, normalization buffers and trained weights together.
    saveModelCheckpoint(modelFile);
    model->eval();
    torch::serialize::OutputArchive archive, modelArchive;
    model->save(modelArchive);
    archive.write("model", modelArchive);
    archive.write("features", c10::IValue(getNnFeatureSchema(features)));
    archive.write("hidden_layers", torch::tensor(hiddenLayers, torch::kInt64), true);
    archive.write("dropout", torch::tensor(dropoutProbability, torch::kFloat64), true);

    const std::string directory = gSystem->DirName(modelFile.c_str());
    gSystem->mkdir(directory.c_str(), true);
    archive.save_to(modelFile);

    if (!std::ifstream(modelFile, std::ios::binary))
        throw std::runtime_error("NN model was not created: " + modelFile);

    logValue("Trained NN model", modelFile);
    logElapsedTime("NN training COMPLETE");
    std::cout << "trainDrellYanNn END\n";
    return modelFile;
}

PredictionResult evaluateDrellYanNn(
    const std::vector<std::string>& features,
    ROOT::RDF::RNode testingDf,
    ROOT::RDF::RNode realEvaluationDf,
    const std::string& modelFile,
    double decisionThreshold,
    double evaluationUsagePercentage,
    double histogramUsagePercentage,
    double falseHistogramUsagePercentage,
    unsigned randomSeed,
    int64_t batchSize,
    unsigned numberOfThreads,
    const std::vector<std::string>& backgroundFilesPaths,
    const std::vector<double>& mcScales,
    const std::vector<std::string>& comparisonModelFiles)
{
    std::cout << "evaluateDrellYanNn START\n";
    std::cout << "Model file: " << modelFile << "\n";

    if (!std::isfinite(decisionThreshold) || decisionThreshold < 0.0 || decisionThreshold > 1.0)
        throw std::runtime_error("NN decision threshold must be in [0, 1]");
    if (!std::isfinite(evaluationUsagePercentage) || evaluationUsagePercentage <= 0.0 || evaluationUsagePercentage > 100.0)
        throw std::runtime_error("Evaluation usage percentage must be in (0, 100]");
    if (batchSize <= 0 || numberOfThreads == 0 ||
        numberOfThreads > static_cast<unsigned>(std::numeric_limits<int>::max()))
        throw std::runtime_error("Invalid NN evaluation batch size or thread count");
    if (!testingDf.HasColumn("Index") || !testingDf.HasColumn("IsDyProcess"))
        throw std::runtime_error("NN testing dataframe is missing Index or IsDyProcess");

    const ULong64_t keepThreshold = static_cast<ULong64_t>(std::llround(evaluationUsagePercentage * 100.0));
    if (keepThreshold == 0) throw std::runtime_error("Evaluation usage percentage rounds to zero");
    if (!std::isfinite(histogramUsagePercentage) ||
        histogramUsagePercentage <= 0.0 || histogramUsagePercentage > 100.0)
        throw std::runtime_error("Histogram usage percentage must be in (0, 100]");
    if (!std::isfinite(falseHistogramUsagePercentage) ||
        falseHistogramUsagePercentage < 0.0 || falseHistogramUsagePercentage > 100.0)
        throw std::runtime_error("Non-DY histogram usage percentage must be in [0, 100]");
    for (const char* name : {"Muon_pt", "Muon_eta", "Muon_phi"})
        if (!testingDf.HasColumn(name))
            throw std::runtime_error(std::string("NN histogram dataframe is missing ") + name);

    const auto useEvaluationEvent = [keepThreshold, randomSeed](ULong64_t index) {
        return mix64(index ^ static_cast<ULong64_t>(randomSeed) ^ 0xd1b54a32d192ed03ULL)
            % 10000ULL < keepThreshold;
    };

    at::set_num_threads(static_cast<int>(numberOfThreads));
    auto model = loadDrellYanNn(features, modelFile);

    auto testingCount = testingDf.Count();
    auto testingDyCount = testingDf.Filter([](bool isDy) { return isDy; }, {"IsDyProcess"}).Count();
    std::vector<ROOT::RDF::RResultHandle> handles = {testingCount, testingDyCount};
    ROOT::RDF::RunGraphs(handles);

    logLine("\n--- NN EVALUATION DATA ---");
    logValue("Testing dataframe events", *testingCount);
    logValue("Testing dataframe DY events", *testingDyCount);
    logValue("Testing dataframe DY [%]",
             *testingCount > 0 ? 100.0 * static_cast<double>(*testingDyCount) / *testingCount : 0.0);

    auto evaluationDf = testingDf.Filter(useEvaluationEvent, {"Index"});
    auto testing = loadDrellYanNnData(features, evaluationDf, "NN evaluation");
    const int64_t evaluatedEvents = testing.inputs.size(0);

    double truePositive = 0.0, trueNegative = 0.0, falsePositive = 0.0, falseNegative = 0.0;
    double totalLoss = 0.0;
    std::vector<std::pair<float, int>> scoredEvents;
    scoredEvents.reserve(static_cast<size_t>(evaluatedEvents));

    auto selectedIndices = std::make_shared<std::unordered_set<ULong64_t>>();
    std::vector<ULong64_t> rejectedIndices;
    rejectedIndices.reserve(static_cast<size_t>(evaluatedEvents));

    torch::NoGradGuard noGrad;
    model->eval();

    for (int64_t start = 0; start < evaluatedEvents;) {
        const int64_t count = std::min(batchSize, evaluatedEvents - start);
        auto labels = testing.labels.narrow(0, start, count);
        auto logits = model->forward(testing.inputs.narrow(0, start, count));

        if (!torch::isfinite(logits).all().item<bool>())
            throw std::runtime_error("NN produced non-finite evaluation logits");

        auto probabilities = torch::sigmoid(logits).contiguous();
        auto loss = torch::nn::functional::binary_cross_entropy_with_logits(logits, labels);
        const double batchLoss = loss.item<double>();
        if (!std::isfinite(batchLoss)) throw std::runtime_error("NN evaluation loss is non-finite");
        totalLoss += batchLoss * count;

        const float* scores = probabilities.data_ptr<float>();
        const float* truth = labels.data_ptr<float>();

        for (int64_t i = 0; i < count; ++i) {
            const bool isDyProcess = truth[i] > 0.5f;
            const bool predictedDy = scores[i] >= decisionThreshold;

            const ULong64_t index = testing.indices.at(static_cast<size_t>(start + i));
            if (predictedDy) selectedIndices->insert(index);
            else rejectedIndices.push_back(index);

            if (isDyProcess && predictedDy) ++truePositive;
            else if (!isDyProcess && !predictedDy) ++trueNegative;
            else if (!isDyProcess && predictedDy) ++falsePositive;
            else ++falseNegative;

            scoredEvents.emplace_back(scores[i], isDyProcess ? 1 : 0);
        }
        start += count;
    }

    const double total = truePositive + trueNegative + falsePositive + falseNegative;
    const double accuracy = (truePositive + trueNegative) / total;
    const double precision = truePositive + falsePositive > 0.0 ? truePositive / (truePositive + falsePositive) : 0.0;
    const double recall = truePositive + falseNegative > 0.0 ? truePositive / (truePositive + falseNegative) : 0.0;
    const double specificity = trueNegative + falsePositive > 0.0 ? trueNegative / (trueNegative + falsePositive) : 0.0;
    const double f1 = precision + recall > 0.0 ? 2.0 * precision * recall / (precision + recall) : 0.0;
    const double significance = truePositive + falsePositive > 0.0 ? truePositive / std::sqrt(truePositive + falsePositive) : 0.0;

    std::sort(scoredEvents.begin(), scoredEvents.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    const double totalSignal = truePositive + falseNegative;
    const double totalBackground = trueNegative + falsePositive;
    double auc = std::numeric_limits<double>::quiet_NaN();

    //Group tied scores before integrating the ROC curve, as in the BDT evaluation.
    if (totalSignal > 0.0 && totalBackground > 0.0) {
        double cumulativeSignal = 0.0, cumulativeBackground = 0.0;
        double previousTpr = 0.0, previousFpr = 0.0, area = 0.0;

        for (size_t i = 0; i < scoredEvents.size();) {
            size_t j = i;
            while (j < scoredEvents.size() && scoredEvents[j].first == scoredEvents[i].first) {
                if (scoredEvents[j].second) ++cumulativeSignal;
                else ++cumulativeBackground;
                ++j;
            }

            const double tpr = cumulativeSignal / totalSignal;
            const double fpr = cumulativeBackground / totalBackground;
            area += (fpr - previousFpr) * (tpr + previousTpr) * 0.5;
            previousTpr = tpr; previousFpr = fpr;
            i = j;
        }
        auc = area;
    }

    logLine("\n--- NN evaluation ---");

    logValue("Model file", modelFile);
    logValue("Evaluation usage [%]", evaluationUsagePercentage);
    logValue("Evaluation random seed", randomSeed);
    logValue("Evaluation batch size", batchSize);
    logValue("Evaluation threads", numberOfThreads);
    logValue("Evaluated events", evaluatedEvents);
    logValue("Model selected events", truePositive + falsePositive);
    logValue("Decision threshold", decisionThreshold);
    logValue("True positives", truePositive);
    logValue("True negatives", trueNegative);
    logValue("False positives", falsePositive);
    logValue("False negatives", falseNegative);
    logValue("Accuracy", accuracy);
    logValue("PRECISION", precision);
    logValue("Recall", recall);
    logValue("Background rejection", specificity);
    logValue("F1", f1);
    logValue("ROC AUC", auc);
    logValue("Log-loss", totalLoss / evaluatedEvents);
    logValue("S/sqrt(S+B)", significance);

    const ULong64_t histogramKeepThreshold = static_cast<ULong64_t>(std::llround(histogramUsagePercentage * 100.0));
    auto histogramDf = evaluationDf.Filter(
        [histogramKeepThreshold, randomSeed](ULong64_t index) {
            return (index * 3571ULL + randomSeed) % 10000ULL < histogramKeepThreshold;
        }, {"Index"});

    // CreateBdtPredictionHistograms(histogramDf, selectedIndices, "nn"); //Not needed
    // CreateBdtFalseHistograms(evaluationDf, rejectedIndices, trueNegative, falseNegative,
    //                          falseHistogramUsagePercentage, randomSeed, "nn");
    // CreateBdtDifferenceHistograms(histogramDf, selectedIndices);
    // CreateBackgroundPredictionHistograms(testingDf, selectedIndices, backgroundFilesPaths);
    // CreateBdtPositiveSourceHistograms(evaluationDf, selectedIndices, backgroundFilesPaths);
    // CreateBdtRejectedSourceHistograms(evaluationDf, rejectedIndices, backgroundFilesPaths);
    // CreateEvaluationDataHistograms(testingDf);
    // auto filteredRealEvaluationDf = realEvaluationDf.Filter(useEvaluationEvent, {"Index"});
    // auto realDataPrediction = RunRealDataDrellYanNnPrediction(features, filteredRealEvaluationDf, model, decisionThreshold, batchSize);

    // CreateBdtRealDataMcComparisonHistograms(
    //     evaluationDf, filteredRealEvaluationDf, selectedIndices,
    //     rejectedIndices, realDataPrediction, mcScales,
    //     backgroundFilesPaths, "nn");

    // const size_t realSelected = static_cast<size_t>(std::count_if(
    //     realDataPrediction.begin(), realDataPrediction.end(),
    //     [](const RealDataBdtPrediction& event) { return event.predictedDy; }));
    // logLine("\n--- REAL-DATA NN PREDICTION ---");
    // logValue("Real-data events predicted", realDataPrediction.size());
    // logValue("Real-data predicted DY", realSelected);
    // logValue("Real-data predicted non-DY", realDataPrediction.size() - realSelected);

    // CreateEvaluationPropertyPlots(histogramDf, selectedIndices, rejectedIndices, backgroundFilesPaths, "nn");
    
    CompareDrellYanNnModels(features, evaluationDf, comparisonModelFiles,decisionThreshold, batchSize);
        
    logElapsedTime("NN evaluation COMPLETE");
    std::cout << "evaluateDrellYanNn END\n";

    PredictionResult result;
    result.truePositive = truePositive;
    result.trueNegative = trueNegative;
    result.falsePositive = falsePositive;
    result.falseNegative = falseNegative;
    result.evaluatedEvents = static_cast<ULong64_t>(evaluatedEvents);
    result.scoredEvents = std::move(scoredEvents);
    result.selectedIndices = std::move(selectedIndices);
    result.rejectedIndices = std::move(rejectedIndices);
    return result;

}

struct CombinedEvaluationPlot {
    EvaluationPropertyBins mc;
    // Model 0 = NN, model 1 = BDT; outcome 0..3 = TP, TN, FP, FN.
    std::array<std::array<std::array<double, 100>, 4>, 2> outcomes{};
};

void SaveFullMcPropertyHistogram(
    const CombinedEvaluationPlot& plot,
    const std::vector<std::string>& sourceNames)
{
    const auto& mc = plot.mc;
    const std::string base = "nn_bdt_" + mc.name + "_mc";
    TCanvas canvas((base + "_canvas").c_str(), "", 1250, 900);
    canvas.SetLeftMargin(0.12);
    canvas.SetRightMargin(0.24);

    THStack stack((base + "_stack").c_str(),
                  ("MC " + mc.axis + " by source;" + mc.axis + ";Events / bin").c_str());
    TLegend legend(0.78, 0.40, 0.99, 0.92);
    legend.SetBorderSize(0);
    legend.SetTextSize(0.025);
    std::vector<std::unique_ptr<TH1D>> hists;
    const int paletteSize = std::max(1, TColor::GetNumberOfColors());
    double maxEvents = 1.0;

    for (size_t s = 0; s < sourceNames.size(); ++s) {
        auto hist = std::make_unique<TH1D>(
            (base + "_source_" + std::to_string(s)).c_str(), "",
            100, mc.min, mc.max);
        hist->SetDirectory(nullptr);
        hist->SetStats(false);
        const int color = TColor::GetColorPalette(static_cast<int>(
            s * (paletteSize - 1) / std::max<size_t>(1, sourceNames.size() - 1)));
        hist->SetFillColor(color);
        hist->SetLineColor(color);
        for (int bin = 0; bin < 100; ++bin)
            hist->SetBinContent(bin + 1, mc.sources[s][bin]);
        stack.Add(hist.get());
        legend.AddEntry(hist.get(), sourceNames[s].c_str(), "f");
        hists.push_back(std::move(hist));
    }

    for (int bin = 0; bin < 100; ++bin) {
        double total = 0.0;
        for (const auto& source : mc.sources) total += source[bin];
        maxEvents = std::max(maxEvents, total);
    }
    stack.SetMinimum(0.0);
    stack.SetMaximum(maxEvents * 1.2);
    stack.Draw("HIST");
    legend.Draw();

    const std::string file = "Images/" + base + ".png";
    canvas.SaveAs(file.c_str());
    logValue("Combined evaluation plot saved", file);
}

void SaveCombinedModelMetrics(const CombinedEvaluationPlot& plot)
{
    const auto& mc = plot.mc;
    const std::string base = "nn_bdt_" + mc.name + "_metrics";
    const double width = (mc.max - mc.min) / 100.0;
    const int colors[4] = {kBlue + 1, kRed + 1, kGreen + 2, kOrange + 7};
    const char* ratioNames[4] = {
        "TP NN/BDT", "TN NN/BDT", "FP NN/BDT", "FN NN/BDT"
    };
    const char* titles[3] = {"Accuracy", "Precision", "NN / BDT"};

    TCanvas canvas((base + "_canvas").c_str(), "", 1250, 1200);
    std::array<std::unique_ptr<TPad>, 3> pads;
    std::array<std::unique_ptr<TH1D>, 3> frames;
    std::array<std::array<TGraph, 4>, 3> curves;
    std::array<std::vector<std::unique_ptr<TLine>>, 3> segments;
    std::array<std::unique_ptr<TLegend>, 3> legends;
    std::unique_ptr<TLine> unity;

    const double bottoms[3] = {0.68, 0.35, 0.00};
    const double tops[3] = {1.00, 0.68, 0.35};
    double maxRatio = 1.0;
    for (int bin = 0; bin < 100; ++bin) {
        for (int kind = 0; kind < 4; ++kind) {
            const double bdtCount = plot.outcomes[1][kind][bin];
            if (bdtCount > 0.0)
                maxRatio = std::max(
                    maxRatio, plot.outcomes[0][kind][bin] / bdtCount);
        }
    }

    for (int panel = 0; panel < 3; ++panel) {
        pads[panel] = std::make_unique<TPad>(
            (base + "_pad_" + std::to_string(panel)).c_str(), "",
            0, bottoms[panel], 1, tops[panel]);
        TPad& pad = *pads[panel];
        pad.SetLeftMargin(0.12);
        pad.SetRightMargin(0.24);
        pad.SetTopMargin(0.07);
        pad.SetBottomMargin(panel == 2 ? 0.28 : 0.06);
        pad.SetTicks(1, 1);
        pad.Draw();
        pad.cd();

        const std::string title =
            ";" + std::string(panel == 2 ? mc.axis : "") + ";" + titles[panel];
        frames[panel] = std::make_unique<TH1D>(
            (base + "_frame_" + std::to_string(panel)).c_str(),
            title.c_str(), 100, mc.min, mc.max);
        TH1D& frame = *frames[panel];
        frame.SetDirectory(nullptr);
        frame.SetStats(false);
        frame.SetMinimum(0.0);
        frame.SetMaximum(panel == 2 ? maxRatio * 1.15 : 1.05);
        frame.GetYaxis()->SetTitleSize(0.075);
        frame.GetYaxis()->SetTitleOffset(0.75);
        frame.GetYaxis()->SetLabelSize(0.065);
        frame.GetXaxis()->SetTitleSize(0.085);
        frame.GetXaxis()->SetLabelSize(panel == 2 ? 0.075 : 0.0);
        frame.Draw("AXIS");

        if (panel == 2) {
            unity = std::make_unique<TLine>(mc.min, 1.0, mc.max, 1.0);
            unity->SetLineStyle(2);
            unity->SetLineColor(kGray + 2);
            unity->Draw();
        }

        std::array<bool, 4> previousValid{};
        std::array<double, 4> previousX{}, previousY{};
        const int curveCount = panel == 2 ? 4 : 2;
        for (int bin = 0; bin < 100; ++bin) {
            const double x = mc.min + (bin + 0.5) * width;
            for (int c = 0; c < curveCount; ++c) {
                double value = 0.0;
                if (panel < 2) {
                    const auto& outcome = plot.outcomes[c];
                    const double tp = outcome[0][bin], tn = outcome[1][bin];
                    const double fp = outcome[2][bin], fn = outcome[3][bin];
                    const double denominator =
                        panel == 0 ? tp + tn + fp + fn : tp + fp;
                    if (denominator == 0.0) {
                        previousValid[c] = false;
                        continue;
                    }
                    value = panel == 0 ? (tp + tn) / denominator
                                       : tp / denominator;
                } else {
                    const double bdtCount = plot.outcomes[1][c][bin];
                    if (bdtCount == 0.0) {
                        previousValid[c] = false;
                        continue;
                    }
                    value = plot.outcomes[0][c][bin] / bdtCount;
                }

                if (previousValid[c]) {
                    auto line = std::make_unique<TLine>(
                        previousX[c], previousY[c], x, value);
                    line->SetLineColor(colors[c]);
                    line->SetLineWidth(2);
                    line->Draw();
                    segments[panel].push_back(std::move(line));
                }
                curves[panel][c].SetPoint(curves[panel][c].GetN(), x, value);
                previousX[c] = x;
                previousY[c] = value;
                previousValid[c] = true;
            }
        }

        legends[panel] = std::make_unique<TLegend>(0.78, 0.55, 0.99, 0.92);
        legends[panel]->SetBorderSize(0);
        legends[panel]->SetTextSize(0.06);
        for (int c = 0; c < curveCount; ++c) {
            TGraph& curve = curves[panel][c];
            curve.SetLineColor(colors[c]);
            curve.SetLineWidth(2);
            curve.SetMarkerColor(colors[c]);
            curve.SetMarkerStyle(20);
            curve.SetMarkerSize(0.8);
            curve.Draw("P SAME");
            legends[panel]->AddEntry(
                &curve, panel == 2 ? ratioNames[c] : (c == 0 ? "NN" : "BDT"),
                "lp");
        }
        legends[panel]->Draw();
        canvas.cd();
    }

    const std::string file = "Images/" + base + ".png";
    canvas.SaveAs(file.c_str());
    logValue("Combined evaluation plot saved", file);
}

void ModelsEvaluation(
    ROOT::RDF::RNode histogramDf,
    const PredictionResult& nn,
    const PredictionResult& bdt,
    const std::string& nnModel,
    const std::string& bdtModel,
    const std::vector<std::string>& backgroundFilesPaths)
{
    struct Spec { const char* name; const char* axis; double min, max; };
    const Spec specs[] = {
        {"LeadingMuon_pt", "Leading muon p_{T} [GeV]", 0, 140},
        {"LeadingMuon_eta", "Leading muon #eta", -2.4, 2.4},
        {"LeadingMuon_phi", "Leading muon #phi [rad]", -3.2, 3.2},
        {"SubleadingMuon_pt", "Subleading muon p_{T} [GeV]", 0, 140},
        {"SubleadingMuon_eta", "Subleading muon #eta", -2.4, 2.4},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]", -3.2, 3.2},
        {"Dimuon_mass", "Dimuon mass [GeV]", 50, 150},
        {"Dimuon_pt", "Dimuon p_{T} [GeV]", 0, 200},
        {"Dimuon_rapidity", "Dimuon rapidity", -3, 3},
        {"Dimuon_phi", "Dimuon #phi [rad]", -3.2, 3.2}
    };

    logValue("Combined evaluation NN model", nnModel);
    logValue("Combined evaluation BDT model", bdtModel);

    std::vector<std::string> sourceNames{"main_dy"};
    for (std::string path : backgroundFilesPaths) {
        const size_t slash = path.find_last_of("/\\");
        if (slash != std::string::npos) path.erase(0, slash + 1);
        const std::string suffix = "_xrootd_files.txt";
        if (path.size() >= suffix.size() &&
            path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0)
            path.erase(path.size() - suffix.size());
        sourceNames.push_back(path);
    }

    std::vector<CombinedEvaluationPlot> plots;
    for (const auto& spec : specs) {
        plots.emplace_back();
        auto& mc = plots.back().mc;
        mc.name = spec.name;
        mc.axis = spec.axis;
        mc.min = spec.min;
        mc.max = spec.max;
        mc.sources.resize(sourceNames.size());
    }

    const std::unordered_set<ULong64_t> nnRejected(
        nn.rejectedIndices.begin(), nn.rejectedIndices.end());
    const std::unordered_set<ULong64_t> bdtRejected(
        bdt.rejectedIndices.begin(), bdt.rejectedIndices.end());
    std::mutex countsMutex;

    auto prepared = makeMuonAndDimuonKinematicsDataFrame(histogramDf);
    prepared.Foreach(
        [&](ULong64_t index, UInt_t source, bool truth,
            float leadPt, float leadEta, float leadPhi,
            float subPt, float subEta, float subPhi,
            float mass, float dimuonPt, float rapidity, float dimuonPhi) {
            if (source < 1 || source > sourceNames.size())
                throw std::runtime_error("Unknown MC source in combined evaluation");

            const bool nnDy = nn.selectedIndices->count(index) != 0;
            const bool bdtDy = bdt.selectedIndices->count(index) != 0;
            const bool bothPredicted =
                (nnDy || nnRejected.count(index)) &&
                (bdtDy || bdtRejected.count(index));
            const int nnKind = truth ? (nnDy ? 0 : 3) : (nnDy ? 2 : 1);
            const int bdtKind = truth ? (bdtDy ? 0 : 3) : (bdtDy ? 2 : 1);
            const std::array<float, 10> values{
                leadPt, leadEta, leadPhi, subPt, subEta, subPhi,
                mass, dimuonPt, rapidity, dimuonPhi
            };

            std::lock_guard<std::mutex> lock(countsMutex);
            for (size_t i = 0; i < plots.size(); ++i) {
                const auto& mc = plots[i].mc;
                const double value = values[i];
                if (!std::isfinite(value) || value < mc.min || value >= mc.max)
                    continue;
                const int bin = static_cast<int>(
                    (value - mc.min) * 100.0 / (mc.max - mc.min));
                ++plots[i].mc.sources[source - 1][bin];
                if (bothPredicted) {
                    ++plots[i].outcomes[0][nnKind][bin];
                    ++plots[i].outcomes[1][bdtKind][bin];
                }
            }
        },
        {"Index", "FILE_CLASSIFICATOR", "IsDyProcess",
         "LeadingMuon_pt", "LeadingMuon_eta", "LeadingMuon_phi",
         "SubleadingMuon_pt", "SubleadingMuon_eta", "SubleadingMuon_phi",
         "Dimuon_mass", "Dimuon_pt", "Dimuon_rapidity", "Dimuon_phi"});

    gSystem->mkdir("Images", true);
    for (const auto& plot : plots) {
        SaveFullMcPropertyHistogram(plot, sourceNames);
        SaveCombinedModelMetrics(plot);
    }
}

void ModelsEvaluationGnnNnBdt(
    ROOT::RDF::RNode histogramDf,
    const PredictionResult& gnn,
    const PredictionResult& nn,
    const PredictionResult& bdt)
{
    struct Spec { const char* name; const char* axis; double min, max; };
    const Spec specs[] = {
        {"LeadingMuon_pt", "Leading muon p_{T} [GeV]", 0, 140},
        {"LeadingMuon_eta", "Leading muon #eta", -2.4, 2.4},
        {"LeadingMuon_phi", "Leading muon #phi [rad]", -3.2, 3.2},
        {"SubleadingMuon_pt", "Subleading muon p_{T} [GeV]", 0, 140},
        {"SubleadingMuon_eta", "Subleading muon #eta", -2.4, 2.4},
        {"SubleadingMuon_phi", "Subleading muon #phi [rad]", -3.2, 3.2},
        {"Dimuon_mass", "Dimuon mass [GeV]", 50, 150},
        {"Dimuon_pt", "Dimuon p_{T} [GeV]", 0, 200},
        {"Dimuon_rapidity", "Dimuon rapidity", -3, 3},
        {"Dimuon_phi", "Dimuon #phi [rad]", -3.2, 3.2}
    };
    struct Plot {
        std::string name, axis;
        double min = 0.0, max = 0.0;
        std::array<std::array<std::array<double, 100>, 4>, 3> outcomes{};
    };

    const std::array<const PredictionResult*, 3> predictions{&gnn, &nn, &bdt};
    const char* modelNames[] = {"GNN", "NN", "BDT"};
    const char* metricNames[] = {"Accuracy", "Precision", "Recall"};
    const int colors[] = {kGreen + 2, kBlue + 1, kRed + 1};

    std::array<std::unordered_set<ULong64_t>, 3> rejected;
    for (size_t m = 0; m < predictions.size(); ++m)
        rejected[m].insert(predictions[m]->rejectedIndices.begin(),
                           predictions[m]->rejectedIndices.end());

    std::vector<Plot> plots;
    for (const auto& spec : specs)
        plots.push_back({spec.name, spec.axis, spec.min, spec.max, {}});

    auto prepared = makeMuonAndDimuonKinematicsDataFrame(histogramDf);
    prepared.Foreach(
        [&](ULong64_t index, bool truth,
            float leadPt, float leadEta, float leadPhi,
            float subPt, float subEta, float subPhi,
            float mass, float dimuonPt, float rapidity, float dimuonPhi) {
            std::array<bool, 3> predicted{};
            for (size_t m = 0; m < predictions.size(); ++m) {
                const auto& result = *predictions[m];
                const bool selected = result.selectedIndices->count(index) != 0;
                if (!selected && rejected[m].count(index) == 0) return;
                predicted[m] = selected;
            }

            const std::array<float, 10> values{
                leadPt, leadEta, leadPhi, subPt, subEta, subPhi,
                mass, dimuonPt, rapidity, dimuonPhi
            };

            for (size_t p = 0; p < plots.size(); ++p) {
                const auto& plot = plots[p];
                const double value = values[p];
                if (!std::isfinite(value) || value < plot.min || value >= plot.max)
                    continue;

                const int bin = static_cast<int>(
                    (value - plot.min) * 100.0 / (plot.max - plot.min));
                for (size_t m = 0; m < predictions.size(); ++m) {
                    const int kind = truth
                        ? (predicted[m] ? 0 : 3)
                        : (predicted[m] ? 2 : 1);
                    ++plots[p].outcomes[m][kind][bin];
                }
            }
        },
        {"Index", "IsDyProcess",
         "LeadingMuon_pt", "LeadingMuon_eta", "LeadingMuon_phi",
         "SubleadingMuon_pt", "SubleadingMuon_eta", "SubleadingMuon_phi",
         "Dimuon_mass", "Dimuon_pt", "Dimuon_rapidity", "Dimuon_phi"});

    gSystem->mkdir("Images", true);
    for (const auto& plot : plots) {
        const std::string base = "gnn_nn_bdt_" + plot.name + "_metrics";
        TCanvas canvas((base + "_canvas").c_str(), "", 1350, 1200);
        std::array<std::unique_ptr<TPad>, 3> pads;
        std::array<std::unique_ptr<TH1D>, 3> frames;
        std::array<std::array<TGraph, 3>, 3> curves;
        std::array<std::unique_ptr<TLegend>, 3> legends;
        const double bottoms[] = {0.67, 0.34, 0.0};
        const double tops[] = {1.0, 0.67, 0.34};
        const double width = (plot.max - plot.min) / 100.0;

        for (int panel = 0; panel < 3; ++panel) {
            pads[panel] = std::make_unique<TPad>(
                (base + "_pad_" + std::to_string(panel)).c_str(), "",
                0, bottoms[panel], 1, tops[panel]);
            pads[panel]->SetLeftMargin(0.14);
            pads[panel]->SetRightMargin(0.30);
            pads[panel]->SetTopMargin(0.07);
            pads[panel]->SetBottomMargin(panel == 2 ? 0.28 : 0.06);
            pads[panel]->SetTicks(1, 1);
            pads[panel]->SetGridx();
            pads[panel]->SetGridy();
            pads[panel]->Draw();
            pads[panel]->cd();

            const std::string title = ";" +
                std::string(panel == 2 ? plot.axis : "") + ";" + metricNames[panel];
            frames[panel] = std::make_unique<TH1D>(
                (base + "_frame_" + std::to_string(panel)).c_str(),
                title.c_str(), 100, plot.min, plot.max);
            frames[panel]->SetDirectory(nullptr);
            frames[panel]->SetStats(false);
            frames[panel]->SetMaximum(1.05);
            frames[panel]->GetYaxis()->SetTitleSize(0.09);
            frames[panel]->GetYaxis()->SetTitleOffset(0.62);
            frames[panel]->GetYaxis()->SetLabelSize(0.075);
            frames[panel]->GetXaxis()->SetTitleSize(0.10);
            frames[panel]->GetXaxis()->SetLabelSize(panel == 2 ? 0.085 : 0.0);
            frames[panel]->Draw("AXIS");

            legends[panel] = std::make_unique<TLegend>(0.73, 0.58, 0.98, 0.92);
            legends[panel]->SetBorderSize(0);
            legends[panel]->SetFillStyle(0);
            legends[panel]->SetTextSize(0.055);

            for (int m = 0; m < 3; ++m) {
                for (int bin = 0; bin < 100; ++bin) {
                    const auto& outcome = plot.outcomes[m];
                    const double tp = outcome[0][bin], tn = outcome[1][bin];
                    const double fp = outcome[2][bin], fn = outcome[3][bin];
                    const double denominator = panel == 0 ? tp + tn + fp + fn
                        : panel == 1 ? tp + fp : tp + fn;
                    if (denominator == 0.0) continue;

                    const double metric = panel == 0 ? (tp + tn) / denominator
                                                     : tp / denominator;
                    curves[panel][m].SetPoint(
                        curves[panel][m].GetN(),
                        plot.min + (bin + 0.5) * width, metric);
                }

                curves[panel][m].SetLineColor(colors[m]);
                curves[panel][m].SetMarkerColor(colors[m]);
                curves[panel][m].SetLineWidth(2);
                curves[panel][m].SetMarkerStyle(20 + m);
                curves[panel][m].Draw("LP SAME");
                legends[panel]->AddEntry(
                    &curves[panel][m], modelNames[m], "lp");
            }

            legends[panel]->Draw();
            canvas.cd();
        }

        const std::string file = "Images/" + base + ".png";
        canvas.SaveAs(file.c_str());
        logValue("GNN NN BDT metrics plot saved", file);
    }
}

constexpr int64_t GnnNodeFeatureWidth = 10;
constexpr int64_t GnnNodeTypeCount = 5;
constexpr int64_t GnnModelNodeWidth = GnnNodeFeatureWidth + GnnNodeTypeCount;
constexpr int64_t GnnGlobalFeatureWidth = 5;
constexpr int64_t GnnEdgeFeatureWidth = 4;

struct GnnRawGraph {
    ULong64_t index = 0;
    std::vector<int> nodeTypes;
    std::vector<float> nodeFeatures;
    std::vector<float> adjacency;
    std::vector<float> globalFeatures;
    float label = 0.0f;
};

struct GnnSample {
    ULong64_t index = 0;
    torch::Tensor nodes;
    torch::Tensor adjacency;
    torch::Tensor globals;
    float label = 0.0f;
};

struct GnnFeatureStats {
    std::array<double, GnnNodeFeatureWidth> nodeMean{};
    std::array<double, GnnNodeFeatureWidth> nodeScale{};
    std::array<double, GnnGlobalFeatureWidth> globalMean{};
    std::array<double, GnnGlobalFeatureWidth> globalScale{};
};

struct GnnMetrics {
    ULong64_t tp = 0, tn = 0, fp = 0, fn = 0;
    double loss = 0.0;
    double accuracy = 0.0;
    double precision = 0.0;
};

float gnnSafe(float value)
{
    return std::isfinite(value) ? value : 0.0f;
}

std::vector<GnnRawGraph> loadDrellYanGnnGraphs(const std::string& path)
{
    std::unique_ptr<TFile> file(TFile::Open(path.c_str(), "READ"));
    if (!file || file->IsZombie())
        throw std::runtime_error("Cannot open GNN graph file: " + path);

    auto* width = dynamic_cast<TParameter<int>*>(file->Get("NodeFeatureWidth"));
    auto* tree = dynamic_cast<TTree*>(file->Get("GraphEvents"));
    if (!width || width->GetVal() != GnnNodeFeatureWidth || !tree)
        throw std::runtime_error("Invalid GraphEvents schema in: " + path);

    TTreeReader reader(tree);
    TTreeReaderArray<Int_t> nodeType(reader, "node_type");
    TTreeReaderArray<Float_t> nodeFeatures(reader, "node_features");
    TTreeReaderArray<Int_t> edgeSrc(reader, "edge_src");
    TTreeReaderArray<Int_t> edgeDst(reader, "edge_dst");
    TTreeReaderArray<Float_t> edgeFeatures(reader, "edge_features");
    TTreeReaderArray<Float_t> globalFeatures(reader, "global_features");
    TTreeReaderValue<Bool_t> isDy(reader, "IsDyProcess");
    TTreeReaderValue<ULong64_t> eventIndex(reader, "Index");

    std::vector<GnnRawGraph> graphs;
    while (reader.Next()) {
        const std::size_t nodeCount = nodeType.GetSize();
        const std::size_t edgeCount = edgeSrc.GetSize();

        if (nodeCount == 0 ||
            nodeFeatures.GetSize() != nodeCount * GnnNodeFeatureWidth ||
            edgeDst.GetSize() != edgeCount ||
            edgeFeatures.GetSize() != edgeCount * GnnEdgeFeatureWidth ||
            globalFeatures.GetSize() != GnnGlobalFeatureWidth)
            throw std::runtime_error("Invalid graph array sizes in: " + path);

        GnnRawGraph graph;
        graph.index = *eventIndex;
        graph.nodeTypes.resize(nodeCount);
        graph.nodeFeatures.resize(nodeCount * GnnNodeFeatureWidth);
        graph.adjacency.assign(nodeCount * nodeCount, 0.0f);
        graph.globalFeatures.resize(GnnGlobalFeatureWidth);
        graph.label = *isDy ? 1.0f : 0.0f;

        for (std::size_t i = 0; i < nodeCount; ++i) {
            const int type = nodeType[i];
            if (type < 0 || type >= GnnNodeTypeCount)
                throw std::runtime_error("Invalid graph node type in: " + path);

            graph.nodeTypes[i] = type;
            for (std::size_t f = 0; f < GnnNodeFeatureWidth; ++f)
                graph.nodeFeatures[i * GnnNodeFeatureWidth + f] =
                    gnnSafe(nodeFeatures[i * GnnNodeFeatureWidth + f]);

            graph.adjacency[i * nodeCount + i] = 1.0f;
        }

        for (std::size_t e = 0; e < edgeCount; ++e) {
            const int src = edgeSrc[e], dst = edgeDst[e];
            if (src < 0 || dst < 0 ||
                src >= static_cast<int>(nodeCount) ||
                dst >= static_cast<int>(nodeCount))
                throw std::runtime_error("Invalid graph edge index in: " + path);

            const float deltaR =
                std::max(0.0f, gnnSafe(edgeFeatures[e * GnnEdgeFeatureWidth + 3]));
            graph.adjacency[static_cast<std::size_t>(src) * nodeCount + dst] =
                std::exp(-deltaR);
        }

        std::vector<double> degree(nodeCount, 0.0);
        for (std::size_t i = 0; i < nodeCount; ++i)
            for (std::size_t j = 0; j < nodeCount; ++j)
                degree[i] += graph.adjacency[i * nodeCount + j];

        for (std::size_t i = 0; i < nodeCount; ++i) {
            for (std::size_t j = 0; j < nodeCount; ++j) {
                const double norm = std::sqrt(degree[i] * degree[j]);
                graph.adjacency[i * nodeCount + j] =
                    norm > 0.0
                        ? static_cast<float>(
                              graph.adjacency[i * nodeCount + j] / norm)
                        : 0.0f;
            }
        }

        for (std::size_t f = 0; f < GnnGlobalFeatureWidth; ++f)
            graph.globalFeatures[f] = gnnSafe(globalFeatures[f]);

        graphs.push_back(std::move(graph));
    }

    if (graphs.empty())
        throw std::runtime_error("No graph events found in: " + path);

    std::cout << path << ": " << graphs.size() << " graphs\n";
    return graphs;
}

GnnFeatureStats fitDrellYanGnnStats(const std::vector<GnnRawGraph>& graphs)
{
    GnnFeatureStats stats;
    stats.nodeScale.fill(1.0);
    stats.globalScale.fill(1.0);

    std::array<double, GnnNodeFeatureWidth> nodeSum{}, nodeSumSq{};
    std::array<double, GnnGlobalFeatureWidth> globalSum{}, globalSumSq{};
    ULong64_t nodeCount = 0;

    for (const auto& graph : graphs) {
        const std::size_t count = graph.nodeTypes.size();
        for (std::size_t n = 0; n < count; ++n) {
            for (std::size_t f = 0; f < GnnNodeFeatureWidth; ++f) {
                const double value = graph.nodeFeatures[n * GnnNodeFeatureWidth + f];
                nodeSum[f] += value;
                nodeSumSq[f] += value * value;
            }
        }
        nodeCount += count;

        for (std::size_t f = 0; f < GnnGlobalFeatureWidth; ++f) {
            const double value = graph.globalFeatures[f];
            globalSum[f] += value;
            globalSumSq[f] += value * value;
        }
    }

    if (nodeCount == 0 || graphs.empty())
        throw std::runtime_error("Cannot normalize empty GNN training graphs");

    for (std::size_t f = 0; f < GnnNodeFeatureWidth; ++f) {
        stats.nodeMean[f] = nodeSum[f] / nodeCount;
        const double variance = std::max(
            0.0, nodeSumSq[f] / nodeCount - stats.nodeMean[f] * stats.nodeMean[f]);
        stats.nodeScale[f] = std::sqrt(variance);
        if (stats.nodeScale[f] < 1e-6) stats.nodeScale[f] = 1.0;
    }

    for (std::size_t f = 0; f < GnnGlobalFeatureWidth; ++f) {
        stats.globalMean[f] = globalSum[f] / graphs.size();
        const double variance = std::max(
            0.0, globalSumSq[f] / graphs.size() -
                     stats.globalMean[f] * stats.globalMean[f]);
        stats.globalScale[f] = std::sqrt(variance);
        if (stats.globalScale[f] < 1e-6) stats.globalScale[f] = 1.0;
    }

    return stats;
}

std::vector<GnnSample> makeDrellYanGnnSamples(
    const std::vector<GnnRawGraph>& graphs,
    const GnnFeatureStats& stats)
{
    const auto options =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    std::vector<GnnSample> samples;
    samples.reserve(graphs.size());

    for (const auto& graph : graphs) {
        const int64_t n = static_cast<int64_t>(graph.nodeTypes.size());
        std::vector<float> nodes(n * GnnModelNodeWidth, 0.0f);
        std::vector<float> globals(GnnGlobalFeatureWidth, 0.0f);

        for (int64_t i = 0; i < n; ++i) {
            for (int64_t f = 0; f < GnnNodeFeatureWidth; ++f) {
                const double value = graph.nodeFeatures[i * GnnNodeFeatureWidth + f];
                nodes[i * GnnModelNodeWidth + f] =
                    static_cast<float>((value - stats.nodeMean[f]) / stats.nodeScale[f]);
            }
            nodes[i * GnnModelNodeWidth + GnnNodeFeatureWidth +
                  graph.nodeTypes[i]] = 1.0f;
        }

        for (int64_t f = 0; f < GnnGlobalFeatureWidth; ++f)
            globals[f] = static_cast<float>(
                (graph.globalFeatures[f] - stats.globalMean[f]) / stats.globalScale[f]);

        GnnSample sample;
        sample.index = graph.index;
        sample.nodes = torch::from_blob(
            nodes.data(), {n, GnnModelNodeWidth}, options).clone();
        sample.adjacency = torch::from_blob(
            const_cast<float*>(graph.adjacency.data()), {n, n}, options).clone();
        sample.globals = torch::from_blob(
            globals.data(), {1, GnnGlobalFeatureWidth}, options).clone();
        sample.label = graph.label;
        samples.push_back(std::move(sample));
    }

    return samples;
}

struct DrellYanGnnImpl : torch::nn::Module {
    torch::nn::Linear conv1{nullptr}, conv2{nullptr};
    torch::nn::Linear dense1{nullptr}, dense2{nullptr}, output{nullptr};
    torch::nn::Dropout dropout{nullptr};

    explicit DrellYanGnnImpl(double dropoutProbability)
    {
        conv1 = register_module("conv1",
            torch::nn::Linear(GnnModelNodeWidth, 64));
        conv2 = register_module("conv2", torch::nn::Linear(64, 64));
        dense1 = register_module("dense1",
            torch::nn::Linear(64 + GnnGlobalFeatureWidth, 64));
        dense2 = register_module("dense2", torch::nn::Linear(64, 32));
        output = register_module("output", torch::nn::Linear(32, 1));
        dropout = register_module(
            "dropout", torch::nn::Dropout(dropoutProbability));
    }

    torch::Tensor forward(
        torch::Tensor nodes, torch::Tensor adjacency, torch::Tensor globals)
    {
        auto hidden = torch::relu(torch::matmul(adjacency, conv1->forward(nodes)));
        hidden = dropout->forward(hidden);
        hidden = torch::relu(torch::matmul(adjacency, conv2->forward(hidden)));

        auto pooled = hidden.mean(0).unsqueeze(0);
        auto combined = torch::cat({pooled, globals}, 1);
        auto connected = dropout->forward(torch::relu(dense1->forward(combined)));
        connected = torch::relu(dense2->forward(connected));
        return output->forward(connected).reshape({-1});
    }
};
TORCH_MODULE(DrellYanGnn);

GnnMetrics evaluateDrellYanGnnSamples(
    DrellYanGnn& model,
    const std::vector<GnnSample>& samples,
    double threshold,
    PredictionResult* predictions = nullptr)
{
    if (samples.empty())
        throw std::runtime_error("Cannot evaluate empty GNN data");

    GnnMetrics result;
    double lossSum = 0.0;
    torch::NoGradGuard noGrad;
    model->eval();

    for (const auto& sample : samples) {
        auto logits = model->forward(
            sample.nodes, sample.adjacency, sample.globals);
        auto labels = torch::full({1}, sample.label, torch::kFloat32);
        const double loss =
            torch::nn::functional::binary_cross_entropy_with_logits(
                logits, labels).item<double>();
        const double probability = torch::sigmoid(logits).item<double>();
        const bool predicted = probability >= threshold;
        const bool actual = sample.label > 0.5f;

        if (predictions) {
            if (predicted) predictions->selectedIndices->insert(sample.index);
            else predictions->rejectedIndices.push_back(sample.index);
            predictions->scoredEvents.emplace_back(
                static_cast<float>(probability), actual ? 1 : 0);
        }

        if (actual && predicted) ++result.tp;
        else if (!actual && !predicted) ++result.tn;
        else if (!actual && predicted) ++result.fp;
        else ++result.fn;

        lossSum += loss;
    }

    const double total = result.tp + result.tn + result.fp + result.fn;
    result.loss = lossSum / total;
    result.accuracy = (result.tp + result.tn) / total;
    result.precision = result.tp + result.fp > 0
        ? static_cast<double>(result.tp) / (result.tp + result.fp) : 0.0;
    return result;
}

std::string trainDrellYanGnn(
    const std::string& trainFile,
    const std::string& validationFile,
    const std::string& modelFile,
    unsigned randomSeed,
    unsigned numberOfEpochs,
    unsigned earlyStoppingPatience,
    int64_t batchSize,
    double learningRate,
    double weightDecay,
    double dropoutProbability,
    double decisionThreshold,
    double earlyStoppingMinDelta,
    unsigned numberOfThreads)
{
    if (trainFile.empty() || validationFile.empty() || modelFile.empty())
        throw std::runtime_error("GNN input and model paths must not be empty");
    if (numberOfEpochs == 0 || earlyStoppingPatience == 0 ||
        batchSize <= 0 || numberOfThreads == 0)
        throw std::runtime_error("Invalid GNN epochs, patience, batch size, or threads");
    if (!std::isfinite(learningRate) || learningRate <= 0.0 ||
        !std::isfinite(weightDecay) || weightDecay < 0.0 ||
        !std::isfinite(dropoutProbability) || dropoutProbability < 0.0 ||
        dropoutProbability >= 1.0 ||
        !std::isfinite(decisionThreshold) || decisionThreshold < 0.0 ||
        decisionThreshold > 1.0 ||
        !std::isfinite(earlyStoppingMinDelta) || earlyStoppingMinDelta < 0.0)
        throw std::runtime_error("Invalid GNN training parameter");

    at::set_num_threads(static_cast<int>(numberOfThreads));
    torch::manual_seed(randomSeed);

    auto trainingRaw = loadDrellYanGnnGraphs(trainFile);
    auto validationRaw = loadDrellYanGnnGraphs(validationFile);
    const GnnFeatureStats stats = fitDrellYanGnnStats(trainingRaw);
    auto training = makeDrellYanGnnSamples(trainingRaw, stats);
    auto validation = makeDrellYanGnnSamples(validationRaw, stats);

    const auto tensorOptions =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    DrellYanGnn model(dropoutProbability);
    torch::optim::Adam optimizer(
        model->parameters(),
        torch::optim::AdamOptions(learningRate).weight_decay(weightDecay));

    std::vector<torch::Tensor> bestParameters;
    double bestValidationLoss = std::numeric_limits<double>::infinity();
    unsigned epochsWithoutImprovement = 0;
    unsigned bestEpoch = 0;
    std::mt19937 rng(randomSeed);

    logLine("\n--- GNN TRAINING ---");
    logValue("GNN training graphs", training.size());
    logValue("GNN validation graphs", validation.size());

    for (unsigned epoch = 0; epoch < numberOfEpochs; ++epoch) {
        model->train();
        std::vector<std::size_t> order(training.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);

        double trainingLossSum = 0.0;
        for (std::size_t start = 0; start < order.size();
             start += static_cast<std::size_t>(batchSize)) {
            const std::size_t count = std::min<std::size_t>(
                static_cast<std::size_t>(batchSize), order.size() - start);
            optimizer.zero_grad();

            for (std::size_t j = 0; j < count; ++j) {
                const auto& sample = training[order[start + j]];
                auto logits = model->forward(
                    sample.nodes, sample.adjacency, sample.globals);
                auto labels = torch::full({1}, sample.label, tensorOptions);
                auto loss =
                    torch::nn::functional::binary_cross_entropy_with_logits(
                        logits, labels);
                const double value = loss.item<double>();
                if (!std::isfinite(value))
                    throw std::runtime_error("GNN training loss is non-finite");

                (loss / static_cast<double>(count)).backward();
                trainingLossSum += value;
            }
            optimizer.step();
        }

        const double trainingLoss = trainingLossSum / training.size();
        const GnnMetrics validationMetrics =
            evaluateDrellYanGnnSamples(model, validation, decisionThreshold);

        std::cout << "GNN epoch " << epoch + 1 << "/" << numberOfEpochs
                  << " train_loss=" << trainingLoss
                  << " val_loss=" << validationMetrics.loss
                  << " val_accuracy=" << validationMetrics.accuracy
                  << " val_precision=" << validationMetrics.precision
                  << " TP=" << validationMetrics.tp
                  << " TN=" << validationMetrics.tn
                  << " FP=" << validationMetrics.fp
                  << " FN=" << validationMetrics.fn << '\n';

        logValue("GNN epoch", epoch + 1);
        logValue("GNN training loss", trainingLoss);
        logValue("GNN validation loss", validationMetrics.loss);
        logValue("GNN validation accuracy", validationMetrics.accuracy);
        logValue("GNN validation precision", validationMetrics.precision);

        if (validationMetrics.loss <
            bestValidationLoss - earlyStoppingMinDelta) {
            bestValidationLoss = validationMetrics.loss;
            bestEpoch = epoch + 1;
            epochsWithoutImprovement = 0;
            bestParameters.clear();
            for (const auto& parameter : model->parameters())
                bestParameters.push_back(parameter.detach().clone());
        } else if (++epochsWithoutImprovement >= earlyStoppingPatience) {
            break;
        }
    }

    if (bestParameters.empty())
        throw std::runtime_error("GNN training produced no validation checkpoint");

    {
        torch::NoGradGuard noGrad;
        auto parameters = model->parameters();
        for (std::size_t i = 0; i < parameters.size(); ++i)
            parameters[i].copy_(bestParameters[i]);
    }

    const std::filesystem::path outputPath(modelFile);
    if (!outputPath.parent_path().empty())
        std::filesystem::create_directories(outputPath.parent_path());

    std::vector<double> nodeMean(stats.nodeMean.begin(), stats.nodeMean.end());
    std::vector<double> nodeScale(stats.nodeScale.begin(), stats.nodeScale.end());
    std::vector<double> globalMean(stats.globalMean.begin(), stats.globalMean.end());
    std::vector<double> globalScale(stats.globalScale.begin(), stats.globalScale.end());

    torch::serialize::OutputArchive archive, modelArchive;
    model->eval();
    model->save(modelArchive);
    archive.write("model", modelArchive);
    archive.write("node_mean", torch::tensor(nodeMean, torch::kFloat64), true);
    archive.write("node_scale", torch::tensor(nodeScale, torch::kFloat64), true);
    archive.write("global_mean", torch::tensor(globalMean, torch::kFloat64), true);
    archive.write("global_scale", torch::tensor(globalScale, torch::kFloat64), true);
    archive.save_to(modelFile);

    logValue("GNN best epoch", bestEpoch);
    logValue("GNN model file", modelFile);
    std::cout << "Saved GNN model: " << modelFile << '\n';
    return modelFile;
}

PredictionResult evaluateDrellYanGnn(
    const std::string& testFile,
    const std::string& modelFile,
    double decisionThreshold,
    double dropoutProbability,
    unsigned numberOfThreads)
{
    if (!std::isfinite(decisionThreshold) ||
        decisionThreshold < 0.0 || decisionThreshold > 1.0 ||
        numberOfThreads == 0)
        throw std::runtime_error("Invalid GNN evaluation parameter");

    at::set_num_threads(static_cast<int>(numberOfThreads));
    auto testRaw = loadDrellYanGnnGraphs(testFile);

    torch::serialize::InputArchive archive, modelArchive;
    archive.load_from(modelFile);
    archive.read("model", modelArchive);

    DrellYanGnn model(dropoutProbability);
    model->load(modelArchive);

    torch::Tensor nodeMeanTensor, nodeScaleTensor;
    torch::Tensor globalMeanTensor, globalScaleTensor;
    archive.read("node_mean", nodeMeanTensor, true);
    archive.read("node_scale", nodeScaleTensor, true);
    archive.read("global_mean", globalMeanTensor, true);
    archive.read("global_scale", globalScaleTensor, true);

    GnnFeatureStats stats;
    for (int64_t i = 0; i < GnnNodeFeatureWidth; ++i) {
        stats.nodeMean[i] = nodeMeanTensor[i].item<double>();
        stats.nodeScale[i] = nodeScaleTensor[i].item<double>();
    }
    for (int64_t i = 0; i < GnnGlobalFeatureWidth; ++i) {
        stats.globalMean[i] = globalMeanTensor[i].item<double>();
        stats.globalScale[i] = globalScaleTensor[i].item<double>();
    }

    const auto testing = makeDrellYanGnnSamples(testRaw, stats);
    PredictionResult predictions;
    const GnnMetrics result =
        evaluateDrellYanGnnSamples(model, testing, decisionThreshold, &predictions);
    const ULong64_t total = result.tp + result.tn + result.fp + result.fn;

    predictions.truePositive = result.tp;
    predictions.trueNegative = result.tn;
    predictions.falsePositive = result.fp;
    predictions.falseNegative = result.fn;
    predictions.evaluatedEvents = total;

    std::cout << "\n--- GNN TEST RESULTS ---\n"
              << "Events: " << total << '\n'
              << "Accuracy: " << result.accuracy << '\n'
              << "Precision: " << result.precision << '\n'
              << "TP=" << result.tp << " TN=" << result.tn
              << " FP=" << result.fp << " FN=" << result.fn << '\n';

    logLine("\n--- GNN TEST RESULTS ---");
    logValue("GNN model file", modelFile);
    logValue("GNN test events", total);
    logValue("GNN decision threshold", decisionThreshold);
    logValue("GNN test loss", result.loss);
    logValue("GNN test accuracy", result.accuracy);
    logValue("GNN test precision", result.precision);
    logValue("GNN test TP", result.tp);
    logValue("GNN test TN", result.tn);
    logValue("GNN test FP", result.fp);
    logValue("GNN test FN", result.fn);

    return predictions;
}

#endif
