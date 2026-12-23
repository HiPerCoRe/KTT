# Tutorials

This folder contains tutorials showcasing various KTT features, sorted by complexity level 
and the likelihood of being necessary for a typical project.
Each tutorial is a self-contained project. 
Most are written in multiple versions -- C++ host code with a Cuda/OpenCL kernel, etc.

Tutorial projects have comments that delimit which parts of the code are similar to a different tutorial and which are unique.

Within each level, the tutorial folders are numbered from 01 in the reading order used below.

## Basic
Showcases basic features that will likely be involved in nearly every project.
- TunerInitialization: Basic tuner initialization. Also a sanity check that KTT is working correctly and can access the 
    accelerator devices. Enumerates all available platforms and devices for convenience, so valid platform and device indices for the
    tuner's constructor can be found.
- KernelTuning: Basic kernel tuning tutorial; shows kernel arguments, reference computation, 
    tuning parameters, thread modifiers, and offline tuning. Has versions with C++ host code for tuning CUDA, OpenCL, Vulkan,
    and C++ kernels.
- ProcessingKernelResults: A few basic ways that one can work with the kernel results after tuning.
- StopConditions: Showcases the use of stop conditions on a very simple kernel. Includes a union stop condition.
- TuningConstraints: Showcases the use of tuning constraints to filter out configurations that would fail or be suboptimal,
    demonstrated on a matrix transpose kernel with work-group size constrained through two tuning parameters.
- MultipleBackends: Program adapted to work with multiple different compute APIs, showing how KTT is designed in a way that lets
    these variants share most of the code. The C++ part sets kernel compiler options through KTT's API and explains the process.
- SearcherChoice: KTT allows one to choose from several pre-defined searchers.
- AlternateLanguages: Shows that KTT can also be used from Python or JSON scripts.

## Intermediate
Showcases features that are good to know about, but might not be necessary for all projects.
- KernelLauncher: KTT allows the user to define a custom kernel launcher -- a C++ lambda function that runs on the CPU
    and can launch kernel definitions through a ComputeInterface instance. This tutorial shows how one can split the work between
    GPU and CPU with this.
- CompositeKernel: A kernel can also be made of several kernel definitions that are tuned together. This tutorial splits a blur
    into two passes and runs them in order with a kernel launcher. The work-group size of every definition is tuned on its own, and
    a common tuning parameter chooses whether the intermediate result is stored row-major or column-major. 
    There is also a practical explanation on the difference between kernel and kernel definition.
- CompilerTuning: Explains the difference between compiler options, compiler tuning, and separate compiler tuning on a sample C++ kernel.
- VectorArgumentCustomization: Shows customization of vector argument handling -- argument memory location (device/host),
    buffer management type (framework/user, with manual uploading and clearing in a kernel launcher), and referencing
    user-provided buffers directly instead of copying them.
- KernelRunning: Shows how to run kernels without tuning, to process actual input data. Includes a demonstration on how to
    transfer new data to the kernel between runs, and how to retrieve that data after each run. In effect, this tutorial lets
    one learn how to use KTT in place of a traditional compute API.
- DynamicTuning: An application can tune during runtime with KTT's dynamic tuning. It is possible to split processing time
    between exploration of different configurations and exploitation of the best known one. One can also use the tuning runs
    to already process actual input. Lastly, tuning can be restarted if input shape changes significantly enough, though that is
    outside the scope of this tutorial. Similarly, an actual application will already have its own system for managing the
    compute API. See ComputeApiInitializer in the Advanced tutorials.

## Advanced
Showcases features that are unlikely to be necessary, but possibly useful for more advanced projects. 
Mostly customization of things usually hidden in KTT's internals.
- CustomArgumentTypes: Shows that kernel arguments can also be of user-defined data types (e.g., structs);
    a user-defined comparison function is used by the tuner to validate results. Has versions with C++ host code for tuning CUDA and OpenCL.
- CustomStopCondition: Demonstrates a simple custom implementation of a stop condition, should the ones provided by KTT be insufficient.
- CustomSearcher: Demonstrates how to implement a basic custom searcher and suggests useful base Searcher methods.
- SimulatedTuning: One can simulate tuning without actually running any kernels. This is useful especially when developing a new
    searcher, as simulated tuning is much faster than the real version. Requires a record of results from running every configuration,
    so timings can be supplied. It is also possible to set the RNG seed for the searcher, which ensures that test runs are deterministic.
- PreciseMeasurement: Shows the PreciseMeasurementParameters class and its behavior when a power measurement library 
    is not linked.
- PowerMeasurement: Explains details and caveats for using the above class to measure power consumption of a kernel.
    Measuring power consumption is complicated by many sources of noise, much more so than ordinary performance measurement.
    Special considerations are thus needed.
- ComputeApiInitializer: Shows that compute API objects (context, streams, buffers) can be created externally and imported
    into KTT through a ComputeApiInitializer; existing device buffers can be added as arguments by handle.
    Has versions with C++ host code for tuning CUDA and OpenCL.
- PythonInterfaces: Shows that it is possible to pass Python classes
    to KTT, e.g. to define a custom searcher or stop condition.

<!-- TODO: database (intermediate/advanced);
           profile based searcher (advanced);
           refinement stage in dynamic tuning (intermediate);
-->
