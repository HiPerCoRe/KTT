#pragma once

#include "ExampleReferenceComputation.h"
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

/** @class Shared part of the database examples (Examples/Database/CoulombSum3dLocal and
  * Examples/Database/CoulombSum3dRemote): the 3D Coulomb sum kernel, its data, tuning space and reference
  * computation. The derived examples only add Run(), which is where the database is used.
  * Both examples load the same kernel files from Examples/Database/Common, so their results share the same source
  * fingerprint and can be compared across the local and the remote database.
  */
class CoulombSum3dDatabaseExample : public ExampleReferenceComputation {
public:
    /** Folder (relative to the KTT root) and base name of the kernel files shared by the database examples. */
    static constexpr const char *KernelFolder = "Examples/Database/Common";
    static constexpr const char *KernelBaseName = "CoulombSum3d";
    /** Benchmark the kernel is saved under. It groups the CUDA, OpenCL and C++ versions of the kernel, whose source
      * fingerprints differ, so that they can be compared. The kernel itself is named after its compute API. */
    static constexpr const char *BenchmarkName = "CoulombSum3d";

protected:
    CoulombSum3dDatabaseExample(int argc, char **argv, std::string exampleFolderPath,
                                std::string defaultKernelFileBaseName) :
        ExampleReferenceComputation(argc, argv, exampleFolderPath,
                                    defaultKernelFileBaseName),
        m_gridWidth(256),
        m_gridHeight(256),
        m_gridDepth(256),
        m_ndRangeDimensions(m_gridWidth, m_gridHeight, m_gridDepth),
        m_workGroupDimensions{1, 1, 1},
        m_numberOfAtoms(256),
        m_gridSpacing(0.5f)
    {
        UseCompilerTuning();
    }

    /** Describes the input of a run, stored with its results as TuningInfo::inputData: an input of the benchmark that
      * the CUDA, OpenCL and C++ kernels share. */
    std::string GetInputData() const
    {
        return "atoms=" + std::to_string(m_numberOfAtoms)
             + ";gridSize=" + std::to_string(m_gridWidth);
    }

    size_t m_gridWidth;
    size_t m_gridHeight;
    size_t m_gridDepth;

    // Total NDRange size matches number of grid points
    ktt::DimensionVector m_ndRangeDimensions;
    const ktt::DimensionVector m_workGroupDimensions;
    const ktt::DimensionVector m_referenceWorkGroupDimensions{16, 16, 16};

    int m_numberOfAtoms;
    float m_gridSpacing;

    std::vector<float> m_atomInfo;
    std::vector<float> m_atomInfoX;
    std::vector<float> m_atomInfoY;
    std::vector<float> m_atomInfoZ;
    std::vector<float> m_atomInfoW;
    std::vector<float> m_energyGrid;

    ktt::ArgumentId m_atomInfoId;
    ktt::ArgumentId m_atomInfoXId;
    ktt::ArgumentId m_atomInfoYId;
    ktt::ArgumentId m_atomInfoZId;
    ktt::ArgumentId m_atomInfoWId;
    ktt::ArgumentId m_numberOfAtomsId;
    ktt::ArgumentId m_gridSpacingId;
    ktt::ArgumentId m_gridDimId;
    ktt::ArgumentId m_energyGridId;

    void InitCLI() override
    {
        ExampleBase::InitCLI();
        m_cli.AddOption({[this](const std::vector<std::string> &args) {
            m_gridWidth = std::stoul(args[0]);
        }, "--gridWidth", "Set the grid width (expects int)", "<width>", 1});
        m_cli.AddOption({[this](const std::vector<std::string> &args) {
            m_gridHeight = std::stoul(args[0]);
        }, "--gridHeight", "Set the grid height (expects int)", "<height>", 1});
        m_cli.AddOption({[this](const std::vector<std::string> &args) {
            m_gridDepth = std::stoul(args[0]);
        }, "--gridDepth", "Set the grid depth (expects int)", "<depth>", 1});
        m_cli.AddOption({[this](const std::vector<std::string> &args) {
            m_numberOfAtoms = std::stoul(args[0]);
        }, "--atoms", "Set the number of atoms (expects int)", "<count>", 1});
        m_cli.AddOption({[this](const std::vector<std::string> &args) {
            m_gridSpacing = std::stof(args[0]);
        }, "--spacing", "Set the grid spacing (expects float)", "<spacing>", 1});
    }

    void InitData() override
    {
        // Declare data variables
        const size_t numberOfGridPoints = m_gridWidth * m_gridHeight * m_gridDepth;
        m_atomInfo.resize(4 * m_numberOfAtoms);
        m_atomInfoX.resize(m_numberOfAtoms);
        m_atomInfoY.resize(m_numberOfAtoms);
        m_atomInfoZ.resize(m_numberOfAtoms);
        m_atomInfoW.resize(m_numberOfAtoms);
        m_energyGrid.resize(numberOfGridPoints, 0.0f);

        FillBuffers<float>({&m_atomInfoX, &m_atomInfoY, &m_atomInfoZ}, 0.0f, 20.0f);
        FillBuffers<float>({&m_atomInfoW}, 0.0f, 0.5f);

        for (int i = 0; i < m_numberOfAtoms; ++i)
        {
            m_atomInfo[4 * i] = m_atomInfoX[i];
            m_atomInfo[4 * i + 1] = m_atomInfoY[i];
            m_atomInfo[4 * i + 2] = m_atomInfoZ[i];
            m_atomInfo[4 * i + 3] = m_atomInfoW[i];
        }
    }

    void InitKernel() override
    {
        // Add all kernel arguments
        m_atomInfoId = m_tuner->AddArgumentVector(m_atomInfo, ktt::ArgumentAccessType::ReadOnly);
        m_atomInfoXId = m_tuner->AddArgumentVector(m_atomInfoX, ktt::ArgumentAccessType::ReadOnly);
        m_atomInfoYId = m_tuner->AddArgumentVector(m_atomInfoY, ktt::ArgumentAccessType::ReadOnly);
        m_atomInfoZId = m_tuner->AddArgumentVector(m_atomInfoZ, ktt::ArgumentAccessType::ReadOnly);
        m_atomInfoWId = m_tuner->AddArgumentVector(m_atomInfoW, ktt::ArgumentAccessType::ReadOnly);
        m_numberOfAtomsId = m_tuner->AddArgumentScalar(m_numberOfAtoms);
        m_gridSpacingId = m_tuner->AddArgumentScalar(m_gridSpacing);
        m_gridDimId = m_tuner->AddArgumentScalar(static_cast<int>(m_gridWidth));
        m_energyGridId = m_tuner->AddArgumentVector(m_energyGrid, ktt::ArgumentAccessType::WriteOnly);

        m_ndRangeDimensions = ktt::DimensionVector(m_gridWidth, m_gridHeight, m_gridDepth);
        // Configure main kernel
        InitKernelDefault("directCoulombSum", "CoulombSum", m_ndRangeDimensions,
            {m_atomInfoId, m_atomInfoXId, m_atomInfoYId, m_atomInfoZId, m_atomInfoWId,
             m_numberOfAtomsId, m_gridSpacingId, m_gridDimId, m_energyGridId});
    }

    void InitTuningSpace() override
    {
        using std::vector;

        UseFastMath();
        UseOpenMP();

        if (m_computeApi == ktt::ComputeApi::OpenCL || m_computeApi == ktt::ComputeApi::CUDA)
        {
            m_tuner->AddParameter(m_kernel, "WORK_GROUP_SIZE_X", vector<uint64_t>{16, 32});
            m_tuner->AddThreadModifier(m_kernel, {m_definition}, ktt::ModifierType::Local, ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X",
                ktt::ModifierAction::Multiply);
            m_tuner->AddThreadModifier(m_kernel, {m_definition}, ktt::ModifierType::Global, ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X",
                ktt::ModifierAction::DivideCeil);

            m_tuner->AddParameter(m_kernel, "WORK_GROUP_SIZE_Y", vector<uint64_t>{1, 2, 4, 8});
            m_tuner->AddThreadModifier(m_kernel, {m_definition}, ktt::ModifierType::Local, ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y",
                ktt::ModifierAction::Multiply);
            m_tuner->AddThreadModifier(m_kernel, {m_definition}, ktt::ModifierType::Global, ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y",
                ktt::ModifierAction::DivideCeil);

            m_tuner->AddParameter(m_kernel, "WORK_GROUP_SIZE_Z", vector<uint64_t>{1});
            m_tuner->AddParameter(m_kernel, "Z_ITERATIONS", vector<uint64_t>{1, 2, 4, 8, 16, 32});
            m_tuner->AddThreadModifier(m_kernel, {m_definition}, ktt::ModifierType::Global, ktt::ModifierDimension::Z, "Z_ITERATIONS",
                ktt::ModifierAction::DivideCeil);

            m_tuner->AddParameter(m_kernel, "INNER_UNROLL_FACTOR", vector<uint64_t>{0, 1, 2, 4, 8, 16, 32});

            auto lt = [](const vector<uint64_t>& vector) {return vector.at(0) < vector.at(1);};
            m_tuner->AddConstraint(m_kernel, {"INNER_UNROLL_FACTOR", "Z_ITERATIONS"}, lt);
            auto par = [](const vector<uint64_t>& vector) {return vector.at(0) * vector.at(1) >= 64;};
            m_tuner->AddConstraint(m_kernel, {"WORK_GROUP_SIZE_X", "WORK_GROUP_SIZE_Y"}, par);

            if (m_computeApi == ktt::ComputeApi::OpenCL)
            {
                m_tuner->AddParameter(m_kernel, "USE_CONSTANT_MEMORY", vector<uint64_t>{0, 1});
                m_tuner->AddParameter(m_kernel, "USE_SOA", vector<uint64_t>{0, 1});
                m_tuner->AddParameter(m_kernel, "VECTOR_SIZE", vector<uint64_t>{1, 2 , 4, 8, 16});

                auto vec = [](const vector<uint64_t>& vector) {return vector.at(0) || vector.at(1) == 1; };
                m_tuner->AddConstraint(m_kernel, {"USE_SOA", "VECTOR_SIZE"}, vec);

                // Individual math optimization flags replacing the global -cl-fast-relaxed-math.
                // -cl-fast-relaxed-math ≈ -cl-finite-math-only + -cl-unsafe-math-optimizations,
                // where -cl-unsafe-math-optimizations implies -cl-mad-enable, -cl-no-signed-zeros,
                // and -cl-denorms-are-zero. Tuning them individually reveals which subset is sufficient.
                m_compilerTuning->AddCompilerParameter("-cl-mad-enable");
                m_compilerTuning->AddCompilerParameter("-cl-no-signed-zeros");
                m_compilerTuning->AddCompilerParameter("-cl-finite-math-only");
                m_compilerTuning->AddCompilerParameter("-cl-denorms-are-zero");
            }
            else // CUDA
            {
                m_tuner->AddParameter(m_kernel, "USE_CONSTANT_MEMORY", vector<uint64_t>{0});
                m_tuner->AddParameter(m_kernel, "USE_SOA", vector<uint64_t>{0, 1});
                m_tuner->AddParameter(m_kernel, "VECTOR_SIZE", vector<uint64_t>{1});

                // Register count limit: trades register file pressure for higher occupancy.
                // Relevant here because energyValue[Z_ITERATIONS] can hold up to 32 floats,
                // creating high register pressure at large Z_ITERATIONS values.
                // 0 = unlimited (compiler decides), others force a ceiling.
                m_compilerTuning->AddCompilerParameter("--maxrregcount ", {"0", "32", "40", "48", "64"});
            }
        }
        else // CPP
        {
            m_tuner->AddParameter(m_kernel, "OMP_COLLAPSE", vector<uint64_t>{0, 1});
            m_tuner->AddParameter(m_kernel, "OMP_SCHEDULING", vector<uint64_t>{0, 1, 2});
            m_tuner->AddParameter(m_kernel, "OMP_SCHED_CHUNK", vector<uint64_t>{2, 4, 8, 16, 32, 64, 128});
            m_tuner->AddParameter(m_kernel, "TILE", vector<uint64_t>{0, 8, 16, 32, 64});

            m_compilerTuning->AddCompilerParameter("-ffast-math");
            m_compilerTuning->AddCompilerParameter("-O", {"1", "2", "3"});
            m_compilerTuning->AddCompilerParameter("-funroll-loops");
            // Auto-vectorization of the inner atom loop (SIMD via AVX2/AVX512 enabled by -march=native).
            m_compilerTuning->AddCompilerParameter("-ftree-vectorize");
            // Software prefetching of the atom SoA arrays in the inner loop (GCC-specific).
            m_compilerTuning->AddCompilerParameter("-fprefetch-loop-arrays");
            // Allows the compiler to skip errno updates in math functions (lighter than -ffast-math,
            // enables vectorization of sqrtf without full unsafe-math semantics).
            m_compilerTuning->AddCompilerParameter("-fno-math-errno");

            auto schedchunk = [](const vector<uint64_t>& vector) {return vector.at(0) == 2 || vector.at(1) == 2; };
            m_tuner->AddConstraint(m_kernel, {"OMP_SCHEDULING", "OMP_SCHED_CHUNK"}, schedchunk);
        }
    }

    void InitReference() override
    {
        //TODO: this is temporary hack, there should be composition of zeroizing and Coulomb kernel,
        // otherwise, multiple profiling runs corrupt results
        m_tuner->SetReferenceComputation(m_energyGridId, [this](void* buffer) {
            float* grid = static_cast<float*>(buffer);

            #pragma omp parallel for
            for (size_t z = 0; z < m_gridDepth; z++)
                for (size_t y = 0; y < m_gridHeight; y++)
                    for (size_t x = 0; x < m_gridWidth; x++)
                    {
                        float e = 0.0f;
                        float gx = static_cast<float>(x) * m_gridSpacing;
                        float gy = static_cast<float>(y) * m_gridSpacing;
                        float gz = static_cast<float>(z) * m_gridSpacing;
                        for (int a = 0; a < m_numberOfAtoms; a++)
                            e += m_atomInfoW[a] * (1.0f / sqrtf((m_atomInfoX[a] - gx) * (m_atomInfoX[a] - gx) +
                                (m_atomInfoY[a] - gy) * (m_atomInfoY[a] - gy) +
                                (m_atomInfoZ[a] - gz) * (m_atomInfoZ[a] - gz)));
                        grid[z * m_gridWidth * m_gridHeight + y * m_gridWidth + x] = e;
                    }
        });
        m_tuner->SetValidationMethod(ktt::ValidationMethod::SideBySideComparison, 0.01);
    }
};
