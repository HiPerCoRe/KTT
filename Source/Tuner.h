/** @file Tuner.h
  * Main part of public API of KTT framework.
  */
#pragma once

#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

// Compatibility for multiple platforms
#include <KttPlatform.h>

// Data types and enums
#include <ComputeEngine/ComputeApi.h>
#include <ComputeEngine/GlobalSizeType.h>
#include <Kernel/ModifierAction.h>
#include <Kernel/ModifierDimension.h>
#include <Kernel/ModifierType.h>
#include <KernelArgument/ArgumentAccessType.h>
#include <KernelArgument/ArgumentDataType.h>
#include <KernelArgument/ArgumentManagementType.h>
#include <KernelArgument/ArgumentMemoryLocation.h>
#include <KernelArgument/ArgumentMemoryType.h>
#include <KernelRunner/ValidationMethod.h>
#include <KernelRunner/ValidationMode.h>
#include <Output/TimeConfiguration/TimeUnit.h>
#include <Output/OutputFormat.h>
#include <Utility/Logger/LoggingLevel.h>
#include <KttTypes.h>
#include <Api/Configuration/PreciseMeasurementParameters.h>
#include <Api/Configuration/RefinementParameters.h>
#include <Api/Configuration/TuningPhase.h>

// Data holders
#include <Api/Configuration/DimensionVector.h>
#include <Api/Configuration/KernelConfiguration.h>
#include <Api/Info/DeviceInfo.h>
#include <Api/Info/PlatformInfo.h>
#include <Api/Info/DatabaseTuningInfo.h>
#include <Api/Output/BufferOutputDescriptor.h>
#include <Api/Output/KernelResult.h>

// Tuner customization
#include <Api/Searcher/Searcher.h>
#include <Api/StopCondition/StopCondition.h>
#include <Api/ComputeApiInitializer.h>

// Half floating-point data type support
#include <Utility/External/half.hpp>

/** @namespace ktt
  * All classes, methods and type aliases related to KTT framework are located inside ktt namespace.
  */
namespace ktt
{

class TunerCore;

/** @class Tuner
  * Class which serves as the main part of public API of KTT framework.
  */
class KTT_API Tuner
{
public:
    /** @fn explicit Tuner(const PlatformIndex platform, const DeviceIndex device, const ComputeApi api)
      * Creates tuner for the specified platform, device and compute API. All compute commands are submitted to a single queue.
      * Indices for available platforms and devices can be retrieved by using GetPlatformInfo() and GetDeviceInfo() methods. If
      * the specified compute API is CUDA or Vulkan, platform index is ignored.
      * @param platform Index for platform used by the tuner.
      * @param device Index for device used by the tuner.
      * @param api Compute API used by the tuner.
      */
    explicit Tuner(const PlatformIndex platform, const DeviceIndex device, const ComputeApi api);

    /** @fn explicit Tuner(const PlatformIndex platform, const DeviceIndex device, const ComputeApi api,
      * const uint32_t computeQueueCount)
      * Creates tuner for the specified platform, device and compute API. Multiple compute queues can be created, based on the
      * specified count. Compute commands to different queues can be submitted by utilizing KernelLauncher and ComputeInterface.
      * Indices for available platforms and devices can be retrieved by using GetPlatformInfo() and GetDeviceInfo() methods. If
      * the specified compute API is CUDA or Vulkan, platform index is ignored.
      * @param platform Index for platform used by the tuner.
      * @param device Index for device used by the tuner.
      * @param api Compute API used by the tuner.
      * @param computeQueueCount Number of compute queues created inside the tuner. Has to be greater than zero.
      */
    explicit Tuner(const PlatformIndex platform, const DeviceIndex device, const ComputeApi api, const uint32_t computeQueueCount);

    /** @fn explicit Tuner(const ComputeApi api, const ComputeApiInitializer& initializer)
      * Creates tuner for the specified compute API using custom initializer. The initializer contains user-provided compute device
      * context and queues.
      * @param api Compute API used by the tuner.
      * @param initializer Custom compute API initializer. See ComputeApiInitializer for more information.
      */
    explicit Tuner(const ComputeApi api, const ComputeApiInitializer& initializer);

    /** @fn explicit Tuner(const ComputeApi api, const ComputeApiInitializer& initializer, std::vector<QueueId>& assignedQueueIds)
      * Creates tuner for the specified compute API using custom initializer. The initializer contains user-provided compute device
      * context and queues. The ids assigned to queues will be added to the provided vector.
      * @param api Compute API used by the tuner.
      * @param initializer Custom compute API initializer. See ComputeApiInitializer for more information.
      * @param assignedQueueIds Ids assigned to compute queues inside initializer by the tuner. The order of assigned ids matches
      * the order of queues inside initializer.
      */
    explicit Tuner(const ComputeApi api, const ComputeApiInitializer& initializer, std::vector<QueueId>& assignedQueueIds);

    /** @fn ~Tuner()
      * Tuner destructor.
      */
    ~Tuner();

    /** @fn KernelDefinitionId AddKernelDefinition(const std::string& name, const std::string& source,
      * const DimensionVector& globalSize, const DimensionVector& localSize, const std::vector<std::string>& typeNames = {})
      * Adds new kernel definition to the tuner. Requires specification of a kernel name, its source code and its global and
      * local thread sizes.
      * @param name Name of a kernel function inside kernel source code. The name must be unique.
      * @param source Kernel source code written in the corresponding compute API language.
      * @param globalSize Dimensions for base kernel global size (e.g., grid size in CUDA, NDRange size in OpenCL).
      * @param localSize Dimensions for base kernel local size (e.g., block size in CUDA, work-group size in OpenCL).
      * @param typeNames Names of types which will be used to instantiate kernel template. Only supported in CUDA kernels.
      * @return Id assigned to kernel definition by the tuner. The id can be used in other API methods.
      */
    KernelDefinitionId AddKernelDefinition(const std::string& name, const std::string& source, const DimensionVector& globalSize,
        const DimensionVector& localSize, const std::vector<std::string>& typeNames = {});

    /** @fn KernelDefinitionId AddKernelDefinition(const std::string& name, const std::string& source,
      * const std::vector<std::string>& typeNames = {})
      * Adds new kernel definition to the tuner. Requires specification of a kernel name and its source code.
      * @param name Name of a kernel function inside kernel source code. The name must be unique.
      * @param source Kernel source code written in the corresponding compute API language.
      * @param typeNames Names of types which will be used to instantiate kernel template. Only supported in CUDA kernels.
      * @return Id assigned to kernel definition by the tuner. The id can be used in other API methods.
      */
    KernelDefinitionId AddKernelDefinition(const std::string& name, const std::string& source,
        const std::vector<std::string>& typeNames = {});

    /** @fn KernelDefinitionId AddKernelDefinitionFromFile(const std::string& name, const std::string& filePath,
      * const DimensionVector& globalSize, const DimensionVector& localSize, const std::vector<std::string>& typeNames = {})
      * Adds new kernel definition to the tuner. Requires specification of a kernel name, file path to its source code and its
      * global and local thread sizes.
      * @param name Name of a kernel function inside kernel source code. The name must be unique.
      * @param filePath Path to file with kernel source code written in the corresponding compute API language.
      * @param globalSize Dimensions for base kernel global size (e.g., grid size in CUDA, NDRange size in OpenCL).
      * @param localSize Dimensions for base kernel local size (e.g., block size in CUDA, work-group size in OpenCL).
      * @param typeNames Names of types which will be used to instantiate kernel template. Only supported in CUDA kernels.
      * @return Id assigned to kernel definition by the tuner. The id can be used in other API methods.
      */
    KernelDefinitionId AddKernelDefinitionFromFile(const std::string& name, const std::string& filePath,
        const DimensionVector& globalSize, const DimensionVector& localSize, const std::vector<std::string>& typeNames = {});

    /** @fn KernelDefinitionId AddKernelDefinitionFromFile(const std::string& name, const std::string& filePath,
      * const std::vector<std::string>& typeNames = {})
      * Adds new kernel definition to the tuner. Requires specification of a kernel name and file path to its source code.
      * @param name Name of a kernel function inside kernel source code. The name must be unique.
      * @param filePath Path to file with kernel source code written in the corresponding compute API language.
      * @param typeNames Names of types which will be used to instantiate kernel template. Only supported in CUDA kernels.
      * @return Id assigned to kernel definition by the tuner. The id can be used in other API methods.
      */
    KernelDefinitionId AddKernelDefinitionFromFile(const std::string& name, const std::string& filePath,
        const std::vector<std::string>& typeNames = {});

    /** @fn KernelDefinitionId GetKernelDefinitionId(const std::string& name, const std::vector<std::string>& typeNames = {}) const
      * Retrieves kernel definition id from the tuner based on provided name and template arguments.
      * @param name Name of a kernel definition.
      * @param typeNames Names of types which were used to instantiate kernel template. Only supported in CUDA kernels.
      * @return Id of the corresponding kernel definition. If no such definition exists, InvalidKernelDefinitionId will be returned.
      */
    KernelDefinitionId GetKernelDefinitionId(const std::string& name, const std::vector<std::string>& typeNames = {}) const;

    /** @fn void RemoveKernelDefinition(const KernelDefinitionId id)
      * Removes kernel definition with the specified id from the tuner. Note that definition can only be removed if it is not
      * associated with any kernel.
      * @param id Id of the kernel definition which will be removed.
      */
    void RemoveKernelDefinition(const KernelDefinitionId id);

    /** @fn void SetArguments(const KernelDefinitionId id, const std::vector<ArgumentId>& argumentIds)
      * Sets arguments for the specified kernel definition.
      * @param id Id of a kernel definition for which the arguments will be set.
      * @param argumentIds Ids of arguments to be used by the specified definition. The order of ids must match the order of
      * kernel arguments inside kernel function. The provided ids must be unique.
      */
    void SetArguments(const KernelDefinitionId id, const std::vector<ArgumentId>& argumentIds);

    /** @fn KernelId CreateSimpleKernel(const std::string& name, const KernelDefinitionId definitionId)
      * Creates simple kernel from the specified definition.
      * @param name Kernel name used during logging and output operations. The name must be unique.
      * @param definitionId Id of kernel definition which will be utilized by the kernel.
      * @return Id assigned to kernel by the tuner. The id can be used in other API methods.
      */
    KernelId CreateSimpleKernel(const std::string& name, const KernelDefinitionId definitionId);

    /** @fn KernelId CreateCompositeKernel(const std::string& name, const std::vector<KernelDefinitionId>& definitionIds,
      * KernelLauncher launcher = nullptr)
      * Creates composite kernel from the specified definitions. Note that kernel launcher is required in order to launch kernels
      * with multiple definitions.
      * @param name Kernel name used during logging and output operations. The name must be unique.
      * @param definitionIds Ids of kernel definitions which will be utilized by the kernel.
      * @param launcher Launcher for the kernel. It can be defined either during kernel creation or later with SetLauncher() method.
      * @return Id assigned to kernel by the tuner. The id can be used in other API methods.
      */
    KernelId CreateCompositeKernel(const std::string& name, const std::vector<KernelDefinitionId>& definitionIds,
        KernelLauncher launcher = nullptr);

    /** @fn void RemoveKernel(const KernelId id)
      * Removes kernel with the specified id from the tuner. If the kernel is used as a reference kernel, the corresponding kernel
      * argument output validation will be disabled.
      * @param id Id of the kernel which will be removed.
      */
    void RemoveKernel(const KernelId id);

    /** @fn void SetLauncher(const KernelId id, KernelLauncher launcher)
      * Specifies kernel launcher for a kernel. Kernel launcher enables customization of kernel execution. This is useful in
      * multiple cases. E.g., running part of the computation in C++ code, utilizing iterative kernel launches or kernels with
      * multiple definitions.
      * @param id Id of kernel for which launcher will be set.
      * @param launcher Launcher for the specified kernel. See ComputeInterface for further information.
      */
    void SetLauncher(const KernelId id, KernelLauncher launcher);

    /** @fn template <typename T> void AddParameter(const KernelId id, const std::string& name, const std::vector<T>& values,
      * const std::string& group = "")
      * Adds new parameter for the specified kernel, providing parameter name and list of allowed values. Parameters will
      * be added to the kernel source code as preprocessor definitions. During the tuning process, tuner will generate configurations
      * for combinations of kernel parameters and their values.
      * @param id Id of kernel for which the parameter will be added.
      * @param name Name of a parameter. Parameter names for a single kernel must be unique.
      * @param values Allowed values for the parameter. Supported value types are 64-bit integer (signed / unsigned), double, bool and
      * string.
      * @param group Optional group inside which the parameter will be added. Tuning configurations are generated separately for each
      * group. This is useful when kernels contain groups of parameters that can be tuned independently. In this way, the total number
      * of generated configurations can be significantly reduced.
      */
    template <typename T>
    void AddParameter(const KernelId id, const std::string& name, const std::vector<T>& values, const std::string& group = "");

    /** @fn void AddCompilerParameter(const KernelId id, const std::string& name, const std::vector<std::string>& values = {},
      * const std::string& group = "")
      * Works exactly as AddParameter(), but for compiler parameters.
      * Adds new compiler parameter for the specified kernel, providing parameter name and optionally list of allowed values.
      * Parameters will be added to the compiler as compiler options.
      * During the tuning process, tuner will generate configurations for combinations of kernel parameters and their values.
      * @param id Id of kernel for which the parameter will be added.
      * @param name Name of a parameter. Parameter names for a single kernel must be unique.
      * @param values Optional allowed values for the parameter. Value type is a string. If left empty, parameter will be either
      * present without any value or completely excluded.
      * @param group Optional group inside which the parameter will be added. Tuning configurations are generated separately for each
      * group. This is useful when kernels contain groups of parameters that can be tuned independently. In this way, the total number
      * of generated configurations can be significantly reduced.
      */
    void AddCompilerParameter(const KernelId id, const std::string& name, const std::vector<std::string>& values = {},
        const std::string& group = "");

    /** @fn void AddSeparateCompilerParameter(const KernelId id, const std::string& name, const std::vector<std::string>& values = {})
      * Works like AddCompilerParameter(), but compiler options added through this function, will be tuned separately (after standard tuning).
      * These compiler options can be tuned with TuneOptions() function.
      * @param id Id of kernel for which the parameter will be added.
      * @param name Name of a parameter. Parameter names for a single kernel must be unique.
      * @param values Optional allowed values for the parameter. Value type is a string. If left empty, parameter will be either
      * present without any value or completely excluded.
      */
    void AddSeparateCompilerParameter(const KernelId id, const std::string& name, const std::vector<std::string>& values = {});

    /** @fn void AddScriptParameter(const KernelId id, const std::string& name, const ParameterValueType valueType,
      * const std::string& valueScript, const std::string& group = "")
      * Adds new parameter for the specified kernel, providing parameter name, value type and a script which generates list of allowed
      * values. Parameters will be added to the kernel source code as preprocessor definitions. During the tuning process, tuner will
      * generate configurations for combinations of kernel parameters and their values.
      * @param id Id of kernel for which the parameter will be added.
      * @param name Name of a parameter. Parameter names for a single kernel must be unique.
      * @param valueType Type of parameter values.
      * @param valueScript Python script which will be executed to generate a list of parameter values. The values of the tuning parameters
      * can be utilized by the script. The default thread size can be accessed from script through variable named "defaultSize".
      * @param group Optional group inside which the parameter will be added. Tuning configurations are generated separately for each
      * group. This is useful when kernels contain groups of parameters that can be tuned independently. In this way, the total number
      * of generated configurations can be significantly reduced.
      */
    void AddScriptParameter(const KernelId id, const std::string& name, const ParameterValueType valueType, const std::string& valueScript,
        const std::string& group = "");

    /** @fn void AddScriptCompilerParameter(const KernelId id, const std::string& name, const ParameterValueType valueType,
      * const std::string& valueScript, const std::string& group = "")
      * Works exactly as AddScriptParameter(), but for compiler parameters.
      * Adds new compiler parameter for the specified kernel, providing parameter name, value type and a script which generates list of allowed
      * values. Compiler parameters will be added as a compiler option. During the tuning process, tuner will
      * generate configurations for combinations of kernel parameters and their values.
      * @param id Id of kernel for which the parameter will be added.
      * @param name Name of a parameter. Parameter names for a single kernel must be unique.
      * @param valueType Type of parameter values.
      * @param valueScript Python script which will be executed to generate a list of parameter values. The values of the tuning parameters
      * can be utilized by the script. The default thread size can be accessed from script through variable named "defaultSize".
      * @param group Optional group inside which the parameter will be added. Tuning configurations are generated separately for each
      * group. This is useful when kernels contain groups of parameters that can be tuned independently. In this way, the total number
      * of generated configurations can be significantly reduced.
      */
    void AddScriptCompilerParameter(const KernelId id, const std::string& name, const ParameterValueType valueType, const std::string& valueScript,
        const std::string& group = "");

    /** @fn void AddScriptSeparateCompilerParameter(const KernelId id, const std::string& name, const ParameterValueType valueType,
      * const std::string& valueScript)
      * Works similarly to AddScriptCompilerParameter(), but for compiler parameters that are tuned separately.
      * For standard tuning, only its first value will be used. Other values can be tuned with TuneOptions.
      * @param id Id of kernel for which the parameter will be added.
      * @param name Name of a parameter. Parameter names for a single kernel must be unique.
      * @param valueType Type of parameter values.
      * @param valueScript Python script which will be executed to generate a list of parameter values. The values of the tuning parameters
      * can be utilized by the script. The default thread size can be accessed from script through variable named "defaultSize".
      */
    void AddScriptSeparateCompilerParameter(const KernelId id, const std::string& name, const ParameterValueType valueType,
        const std::string& valueScript);

    /** @fn void AddThreadModifier(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds, const ModifierType type,
      * const ModifierDimension dimension, const std::vector<std::string>& parameters, ModifierFunction function)
      * Adds thread modifier function for the specified kernel. The function receives thread size in the specified dimension and
      * values of the specified kernel parameters as input and returns modified thread size based on these values. Thread modifiers
      * are useful in cases when kernel parameters affect number of required kernel threads. If multiple thread modifiers are
      * specified for the same type and dimension, they are applied in order of their addition.
      * @param id Id of kernel for which the modifier will be set.
      * @param definitionIds Kernel definitions whose thread sizes will be affected by the thread modifier.
      * @param type Type of the thread modifier. See ::ModifierType for more information.
      * @param dimension Dimension which will be affected by the modifier. See ::ModifierDimension for more information.
      * @param parameters Names of kernel parameters whose values will be passed into the modifier function. The order of parameter
      * names will correspond to the order of parameter values inside the modifier function vector argument. The corresponding
      * parameters must be added to the tuner with AddParameter() before calling this method. Only parameters with the unsigned integer
      * type can be used with thread modifiers.
      * @param function Function which receives thread size in the specified kernel dimension and values of kernel parameters as input
      * and returns modified thread size based on these values.
      */
    void AddThreadModifier(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds, const ModifierType type,
        const ModifierDimension dimension, const std::vector<std::string>& parameters, ModifierFunction function);

    /** @fn void AddThreadModifier(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds, const ModifierType type,
      * const ModifierDimension dimension, const std::string& parameter, const ModifierAction action)
      * Adds thread modifier function for the specified kernel. This is a simplified version of the thread modifier method which
      * supports only a single kernel parameter and limited number of actions, but is easier to use. If multiple thread modifiers
      * are specified for the same type and dimension, they are applied in order of their addition.
      * @param id Id of kernel for which the modifier will be set.
      * @param definitionIds Kernel definitions whose thread sizes will be affected by the thread modifier.
      * @param type Type of the thread modifier. See ::ModifierType for more information.
      * @param dimension Dimension which will be affected by the thread modifier. See ::ModifierDimension for more information.
      * @param parameter Name of a kernel parameter whose value will be utilized by the thread modifier. The corresponding
      * parameter must be added to the tuner with AddParameter() before calling this method. Only parameters with the unsigned integer
      * type can be used with thread modifiers.
      * @param action Action of the thread modifier. See ::ModifierAction for more information.
      */
    void AddThreadModifier(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds, const ModifierType type,
        const ModifierDimension dimension, const std::string& parameter, const ModifierAction action);

    /** @fn void AddScriptThreadModifier(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds,
      * const ModifierType type, const ModifierDimension dimension, const std::string& script)
      * Adds thread modifier function for the specified kernel. Thread modifiers are useful in cases when kernel parameters affect
      * number of required kernel threads. If multiple thread modifiers are specified for the same type and dimension, they are applied
      * in order of their addition. This version of thread modifier requires inclusion of Python backend.
      * @param id Id of kernel for which the modifier will be set.
      * @param definitionIds Kernel definitions whose thread sizes will be affected by the thread modifier.
      * @param type Type of the thread modifier. See ::ModifierType for more information.
      * @param dimension Dimension which will be affected by the modifier. See ::ModifierDimension for more information.
      * @param script Python script which will be executed to evaluate the constraint. The values of the tuning parameters can be
      * utilized by the script. The default thread size can be accessed from script through variable named "defaultSize".
      */
    void AddScriptThreadModifier(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds, const ModifierType type,
        const ModifierDimension dimension, const std::string& script);

    /** @fn void AddConstraint(const KernelId id, const std::vector<std::string>& parameters, ConstraintFunction function)
      * Adds constraint for the specified kernel. Constraints are used to prevent generating of configurations with conflicting
      * combinations of parameter values.
      * @param id Id of kernel for which the constraint will be added.
      * @param parameters Names of kernel parameters which will be affected by the constraint function. The order of parameter
      * names corresponds to the order of parameter values inside the constraint function vector argument. Note that constraints
      * can only be added between parameters which belong into the same group. The corresponding parameters must be added to the
      * tuner with AddParameter() before calling this method. Only parameters with the unsigned integer type can be used with constraints.
      * @param function Function which returns true if the provided combination of parameter values is valid. Returns false otherwise.
      */
    void AddConstraint(const KernelId id, const std::vector<std::string>& parameters, ConstraintFunction function);

    /** @fn void AddGenericConstraint(const KernelId id, const std::vector<std::string>& parameters, GenericConstraintFunction function)
      * Adds constraint for the specified kernel. Constraints are used to prevent generating of configurations with conflicting
      * combinations of parameter values.
      * @param id Id of kernel for which the constraint will be added.
      * @param parameters Names of kernel parameters which will be affected by the constraint function. The order of parameter
      * names corresponds to the order of parameter values inside the constraint function vector argument. Note that constraints
      * can only be added between parameters which belong into the same group. The corresponding parameters must be added to the
      * tuner with AddParameter() before calling this method.
      * @param function Function which returns true if the provided combination of parameter values is valid. Returns false otherwise.
      */
    void AddGenericConstraint(const KernelId id, const std::vector<std::string>& parameters, GenericConstraintFunction function);

    /** @fn void AddScriptConstraint(const KernelId id, const std::vector<std::string>& parameters, const std::string& script)
      * Adds constraint for the specified kernel. Constraints are used to prevent generating of configurations with conflicting
      * combinations of parameter values. This version of constraint addition requires inclusion of Python backend.
      * @param id Id of kernel for which the constraint will be added.
      * @param parameters Names of kernel parameters which will be affected by the constraint. Note that constraints can only be
      * added between parameters which belong into the same group. The corresponding parameters must be added to the tuner with
      * AddParameter() before calling this method.
      * @param script Python script which will be executed to evaluate the constraint. The values of the specified parameters
      * can be utilized by the script.
      */
    void AddScriptConstraint(const KernelId id, const std::vector<std::string>& parameters, const std::string& script);

    /** @fn void SetProfiledDefinitions(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds)
      * Enables profiling of specified kernel definitions. This is useful if only some definitions inside the kernel need to be
      * profiled. By default, profiling is enabled only for the first definition specified during kernel creation. Note that this
      * method has effect only if kernel profiling functionality is enabled. See SetKernelProfiling() method for more information.
      * @param id Id of kernel for which the profiled definitions will be set.
      * @param definitionIds Ids of definitions inside the kernel for which the profiling will be enabled.
      */
    void SetProfiledDefinitions(const KernelId id, const std::vector<KernelDefinitionId>& definitionIds);

    /** @fn template <typename T> ArgumentId AddArgumentVector(const std::vector<T>& data, const ArgumentAccessType accessType,
      * const ArgumentId& customId = "")
      * Adds new vector argument to the tuner. Makes copy of argument data, so the source data vector remains unaffected by tuner
      * operations. Argument data will be accessed from device memory during its usage by compute API. The compute API buffer
      * will be automatically created and managed by the KTT framework.
      * @param data Kernel argument data. The data type must be trivially copyable. Bool, reference or pointer types are not supported.
      * @param accessType Access type specifies whether argument is used for input or output. See ::ArgumentAccessType for more
      * information.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    template <typename T>
    ArgumentId AddArgumentVector(const std::vector<T>& data, const ArgumentAccessType accessType, const ArgumentId& customId = "");

    /** @fn template <typename T> ArgumentId AddArgumentVector(std::vector<T>& data, const ArgumentAccessType accessType,
      * const ArgumentMemoryLocation memoryLocation, const ArgumentManagementType managementType, const bool referenceUserData,
      * const ArgumentId& customId = "")
      * Adds new vector argument to the tuner. Allows wide range of argument customization options.
      * @param data Kernel argument data. The data type must be trivially copyable. Bool, reference or pointer types are not supported.
      * @param accessType Access type specifies whether argument is used for input or output. See ::ArgumentAccessType for more
      * information.
      * @param memoryLocation Memory location specifies whether argument data will be accessed from device or host memory during its
      * usage by compute API. See ::ArgumentMemoryLocation for more information.
      * @param managementType Management type specifies who is responsible for creating, managing data and destroying compute API buffer
      * corresponding to the argument. See ::ArgumentManagementType for more information.
      * @param referenceUserData If set to true, tuner will store reference to source data and will access it directly during buffer
      * operations. This results in lower memory overhead, but relies on a user to keep data in the source vector valid. If set to
      * false, copy of the data will be made by the tuner.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    template <typename T>
    ArgumentId AddArgumentVector(std::vector<T>& data, const ArgumentAccessType accessType, const ArgumentMemoryLocation memoryLocation,
        const ArgumentManagementType managementType, const bool referenceUserData, const ArgumentId& customId = "");

    /** @fn template <typename T> ArgumentId AddArgumentVector(ComputeBuffer buffer, const size_t bufferSize,
      * const ArgumentAccessType accessType, const ArgumentMemoryLocation memoryLocation, const ArgumentId& customId = "")
      * Adds new vector argument to the tuner. The argument buffer is created and managed by user and depending on the compute API,
      * can be either CUdeviceptr or cl_mem handle. The tuner will not destroy the argument.
      * @param buffer User-provided memory buffer.
      * @param bufferSize Size of the provided user buffer in bytes.
      * @param accessType Access type specifies whether argument is used for input or output. See ::ArgumentAccessType for more
      * information.
      * @param memoryLocation Memory location specifies whether argument data will be accessed from device or host memory during its
      * usage by compute API. See ::ArgumentMemoryLocation for more information.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    template <typename T>
    ArgumentId AddArgumentVector(ComputeBuffer buffer, const size_t bufferSize, const ArgumentAccessType accessType,
        const ArgumentMemoryLocation memoryLocation, const ArgumentId& customId = "");

    /** @fn ArgumentId AddArgumentVector(ComputeBuffer buffer, const size_t bufferSize, const size_t elementSize,
      * const ArgumentAccessType accessType, const ArgumentMemoryLocation memoryLocation, const ArgumentId& customId = "")
      * Adds new vector argument to the tuner. The argument buffer is created and managed by user and depending on the compute API, can
      * be either CUdeviceptr or cl_mem handle. The tuner will not destroy the argument. This method can be utilized when templated
      * version of argument addition cannot be used. When using validation for arguments added through this method, value comparator
      * must always be provided.
      * @param buffer User-provided memory buffer.
      * @param bufferSize Size of the provided user buffer in bytes.
      * @param elementSize Size of a single element inside buffer in bytes (e.g., 4 for 32-bit float).
      * @param accessType Access type specifies whether argument is used for input or output. See ::ArgumentAccessType for more
      * information.
      * @param memoryLocation Memory location specifies whether argument data will be accessed from device or host memory during its
      * usage by compute API. See ::ArgumentMemoryLocation for more information.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    ArgumentId AddArgumentVector(ComputeBuffer buffer, const size_t bufferSize, const size_t elementSize,
        const ArgumentAccessType accessType, const ArgumentMemoryLocation memoryLocation, const ArgumentId& customId = "");

    /** @fn ArgumentId AddArgumentVectorFromFile(const std::string& filePath, const ArgumentDataType dataType, const size_t elementSize,
      * const ArgumentAccessType accessType, const ArgumentMemoryLocation memoryLocation = ArgumentMemoryLocation::Device,
      * const ArgumentManagementType managementType = ArgumentManagementType::Framework, const ArgumentId& customId = "")
      * Adds new vector argument to the tuner. Loads the argument data from the specified binary file.
      * @param filePath Path to the file from which argument data will be loaded.
      * @param dataType Type of the argument data.
      * @param elementSize Size of a single element inside the argument in bytes (e.g., 4 for 32-bit float).
      * @param accessType Access type specifies whether argument is used for input or output. See ::ArgumentAccessType for more
      * information.
      * @param memoryLocation Memory location specifies whether argument data will be accessed from device or host memory during its
      * usage by compute API. See ::ArgumentMemoryLocation for more information.
      * @param managementType Management type specifies who is responsible for creating, managing data and destroying compute API buffer
      * corresponding to the argument. See ::ArgumentManagementType for more information.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    ArgumentId AddArgumentVectorFromFile(const std::string& filePath, const ArgumentDataType dataType, const size_t elementSize,
        const ArgumentAccessType accessType, const ArgumentMemoryLocation memoryLocation = ArgumentMemoryLocation::Device,
        const ArgumentManagementType managementType = ArgumentManagementType::Framework, const ArgumentId& customId = "");

    /** @fn ArgumentId AddArgumentVectorFromGenerator(const std::string& generatorFunction, const ArgumentDataType dataType,
      * const size_t bufferSize, const size_t elementSize, const ArgumentAccessType accessType,
      * const ArgumentMemoryLocation memoryLocation = ArgumentMemoryLocation::Device,
      * const ArgumentManagementType managementType = ArgumentManagementType::Framework, const ArgumentId& customId = "")
      * Adds new vector argument to the tuner. Generates the argument data from the specified Python script.
      * @param generatorFunction Python function which generates the elements inside the argument. It is called once per each element
      * index, with the index value being stored in a Python local variable named 'i'.
      * @param dataType Type of the argument data.
      * @param bufferSize Size of the generated buffer in bytes.
      * @param elementSize Size of a single element inside the argument in bytes (e.g., 4 for 32-bit float).
      * @param accessType Access type specifies whether argument is used for input or output. See ::ArgumentAccessType for more
      * information.
      * @param memoryLocation Memory location specifies whether argument data will be accessed from device or host memory during its
      * usage by compute API. See ::ArgumentMemoryLocation for more information.
      * @param managementType Management type specifies who is responsible for creating, managing data and destroying compute API buffer
      * corresponding to the argument. See ::ArgumentManagementType for more information.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    ArgumentId AddArgumentVectorFromGenerator(const std::string& generatorFunction, const ArgumentDataType dataType,
        const size_t bufferSize, const size_t elementSize, const ArgumentAccessType accessType,
        const ArgumentMemoryLocation memoryLocation = ArgumentMemoryLocation::Device,
        const ArgumentManagementType managementType = ArgumentManagementType::Framework, const ArgumentId& customId = "");

    /** @fn void SaveArgumentVector(const ArgumentId& id, const std::string& filePath)
      * Saves the data of the specified vector argument into raw binary file.
      * @param id Id of vector argument that will be saved.
      * @param filePath Path to the file where argument data will be saved.
      */
    void SaveArgumentVector(const ArgumentId& id, const std::string& filePath);

    /** @fn template <typename T> ArgumentId AddArgumentScalar(const T& data, const ArgumentId& customId = "")
      * Adds new scalar argument to the tuner. All scalar arguments are read-only.
      * @param data Kernel argument data. The data type must be trivially copyable. Bool, reference or pointer types are not supported.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    template <typename T>
    ArgumentId AddArgumentScalar(const T& data, const ArgumentId& customId = "");

    /** @fn ArgumentId AddArgumentScalar(const void* data, const size_t dataSize, const ArgumentId& customId = "")
      * Adds new scalar argument to the tuner. All scalar arguments are read-only. This method can be utilized when templated version
      * of scalar argument addition cannot be used.
      * @param data Pointer to memory with kernel argument data.
      * @param dataSize Size of data in bytes (e.g., 4 for 32-bit float).
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    ArgumentId AddArgumentScalar(const void* data, const size_t dataSize, const ArgumentId& customId = "");

    /** @fn void UpdateScalarArgument(const ArgumentId& id, const void* data)
      * Updates the data of the specified scalar argument. Only the data stored by the tuner are changed, nothing is transferred
      * to the device. Every following run of a kernel that uses the argument therefore uses the new data. This differs from
      * ComputeInterface::UpdateScalarArgument(), which updates the scalar argument only under the currently launched kernel.
      * @param id Id of scalar argument which will be updated.
      * @param data Pointer to new data for scalar argument. The data must have matching kernel argument data type.
      */
    void UpdateScalarArgument(const ArgumentId& id, const void* data);

    /** @fn template <typename T> ArgumentId AddArgumentLocal(const size_t localMemorySize, const ArgumentId& customId = "")
      * Adds new local memory (shared memory in CUDA) argument to the tuner. All local memory arguments are read-only and cannot be
      * initialized from host memory. In case of CUDA API usage, local memory arguments cannot be directly set as kernel function
      * arguments. Setting a local memory argument to kernel in CUDA means that corresponding amount of memory will be allocated for
      * kernel to use. In that case, all local memory argument ids should be specified at the end of the vector when calling
      * SetArguments() method.
      * @param localMemorySize Size of kernel argument in bytes.
      * @param customId Custom argument id that can be specified instead of a default.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    template <typename T>
    ArgumentId AddArgumentLocal(const size_t localMemorySize, const ArgumentId& customId = "");

    /** @fn template <typename T> ArgumentId AddArgumentSymbol(const T& data, const ArgumentId& customId = "", const std::string& symbolName = "")
      * Adds new symbol argument to the tuner.
      * @param data Kernel argument data. The data type must be trivially copyable. Bool, reference or pointer types are not supported.
      * @param customId Custom argument id that can be specified instead of a default.
      * @param symbolName Name of the corresponding symbol in kernel source code. Only utilized when tuner is using CUDA API. The symbol
      * name must be unique.
      * @return Id assigned to kernel argument by tuner. The id can be used in other API methods.
      */
    template <typename T>
    ArgumentId AddArgumentSymbol(const T& data, const ArgumentId& customId = "", const std::string& symbolName = "");

    /** @fn void RemoveArgument(const ArgumentId& id)
      * Removes argument with the specified id from the tuner. Note that argument can only be removed if it is not associated with
      * any kernel definition.
      * @param id Id of the argument which will be removed.
      */
    void RemoveArgument(const ArgumentId& id);

    /** @fn void SetReadOnlyArgumentCache(const bool flag)
      * Toggles caching of read-only kernel arguments which have management type set to framework. This can significantly speed up
      * tuning, since arguments are uploaded into compute API buffers only once. Caching is enabled by default. Users who wish to
      * modify read-only arguments inside kernel launcher may want to disable this behaviour.
      * @param flag If true, read-only argument caching is enabled. It is disabled otherwise.
      */
    void SetReadOnlyArgumentCache(const bool flag);

    /** @fn void SetWriteOnlyArgumentZero(const bool flag)
      * When enabled, write-only kernel arguments are kept in GPU memory across configurations and zeroed in-place
      * (via cuMemset) instead of being freed and reallocated for each configuration. This keeps buffer addresses
      * stable across the tuning run, eliminating per-configuration variation in DRAM partition mapping that can
      * otherwise cause measurement instability. Disabled by default.
      * @param flag If true, write-only argument zeroing is enabled. It is disabled otherwise.
      */
    void SetWriteOnlyArgumentZero(const bool flag);

    /** @fn void UpdateBuffer(const ArgumentId& id)
      * Updates data in the compute buffer of a specified vector argument. Same behaviour as ComputeInterface::UpdateBuffer():
      * If the compute buffer of the argument does not exist yet, it is created and the data are uploaded into it.
      * If the buffer already exists, its content is replaced without any allocations.
      * Except: duration of this call is not counted towards kernel's total duration (as it would be in the ComputeInterface 
      * call) or data movement overhead (as it would be with framework-managed buffers).
      * @param id Id of vector argument which will be uploaded. The argument's management type should be User, not Framework,
      * to avoid duplicate work and possible inconsistencies.
      * @param dataPtr Pointer to the raw data in host memory. If dataPtr is nullptr, the data are taken from 
      * the argument, which means either a copy managed by KTT, or a reference back to user data 
      * (see argument referenceUserData of Tuner::AddArgumentVector).
      * @param dataSize Size in bytes of buffer portion which will be uploaded from the specified source, starting with the first
      * byte. If zero, the entire buffer will be uploaded.
      */
    void UpdateBuffer(const ArgumentId& id, const void *dataPtr = nullptr, const size_t dataSize = 0);

    /** @fn void DownloadBuffer(const ArgumentId& id, void* destination, const size_t dataSize = 0)
      * Downloads the specified vector argument from its compute buffer. The transfer is submitted to the default queue and the
      * method returns after it is finished. The compute buffer of the argument must already exist, which is the case after the
      * argument has been uploaded to the device for the first time (e.g., by a previous call to Run() or TuneIteration() or
      * UpdateBuffer()).
      * Note that duration of this call is not counted towards kernel's total duration (as it would be in the ComputeInterface 
      * call) or data movement overhead (as it would be with framework-managed buffers).
      * @param id Id of vector argument which will be downloaded.
      * @param destination Buffer where the argument data will be downloaded. Its size must be equal or greater than the specified
      * data size.
      * @param dataSize Size in bytes of buffer portion which will be downloaded to specified destination, starting with the first
      * byte. If zero, the entire buffer will be downloaded.
      */
    void DownloadBuffer(const ArgumentId& id, void* destination, const size_t dataSize = 0);

    /** @fn void ClearBuffer(const ArgumentId& id)
      * Removes compute buffer for the specified vector argument. This method should be used mainly with arguments with
      * ::ArgumentManagementType set to User.
      * Note that duration of this call is not counted towards kernel's total duration (as it would be in the ComputeInterface 
      * call) or data movement overhead (as it would be with framework-managed buffers).
      * @param id Id of vector argument whose buffer will be removed.
      */
    void ClearBuffer(const ArgumentId& id);

    /** @fn KernelResult Run(const KernelId id, const KernelConfiguration& configuration,
      * const std::vector<BufferOutputDescriptor>& output)
      * Runs kernel using the specified configuration.
      * @param id Id of kernel which will be run.
      * @param configuration Configuration under which the kernel will be launched. See KernelConfiguration for more information.
      * @param output User-provided memory locations for kernel arguments which should be retrieved. See BufferOutputDescriptor
      * for more information.
      * @return Result containing information about kernel computation. See KernelResult for more information.
      */
    KernelResult Run(const KernelId id, const KernelConfiguration& configuration, const std::vector<BufferOutputDescriptor>& output);

    /** @fn KernelResult Run(const KernelId id, const KernelConfiguration& configuration, const KernelDimensions& dimensions,
      * const std::vector<BufferOutputDescriptor>& output)
      * Runs kernel using the specified dimensions and configuration.
      * @param id Id of kernel which will be run.
      * @param configuration Configuration under which the kernel will be launched. See KernelConfiguration for more information.
      * @param dimensions Global and local sizes with which the kernel will be launched. If no dimensions are specified for some
      * definition, the sizes specified during its addition will be used.
      * @param output User-provided memory locations for kernel arguments which should be retrieved. See BufferOutputDescriptor
      * for more information.
      * @return Result containing information about kernel computation. See KernelResult for more information.
      */
    KernelResult Run(const KernelId id, const KernelConfiguration& configuration, const KernelDimensions& dimensions,
        const std::vector<BufferOutputDescriptor>& output);

    /** @fn void SetProfiling(const bool flag)
      * Toggles profiling of kernels inside the tuner. Profiled kernel runs generate profiling counters which can be used by
      * searchers and stop conditions for more accurate performance measurement. Profiling counters can also be retrieved through
      * API and saved into a file with kernel results. Note that enabling profiling will result in longer tuning times because
      * profiled kernels have to be launched multiple times with the same configuration in order to collect all profiling counters.
      * Asynchronous kernel launches are not supported when kernel profiling is enabled. Kernel profiling is disabled by default.
      * @param flag If true, kernel profiling is enabled. It is disabled otherwise.
      */
    void SetProfiling(const bool flag);

    /** @fn bool GetProfiling()
      * Returns whether profiling is switched on.
      * @return true if KTT is set to collect profiling metrics, false otherwise.
      */
    bool GetProfiling();

    /** @fn void SetValidationMethod(const ValidationMethod method, const double toleranceThreshold)
      * Sets validation method and tolerance threshold for floating-point argument validation. Default validation method is side
      * by side comparison. Default tolerance threshold is 1e-4.
      * @param method Validation method which will be used for floating-point argument validation. See ::ValidationMethod for more
      * information.
      * @param toleranceThreshold Output validation threshold. If difference between tuned kernel output and reference output is
      * within the threshold, the tuned kernel output will be considered correct.
      */
    void SetValidationMethod(const ValidationMethod method, const double toleranceThreshold);

    /** @fn void SetValidationMode(const ValidationMode mode)
      * Sets mode under which kernel output validation is enabled. By default, output validation is enabled only during kernel
      * tuning.
      * @param mode Bitfield of modes under which kernel output validation is enabled. See ::ValidationMode for more information.
      */
    void SetValidationMode(const ValidationMode mode);

    /** @fn void SetValidationRange(const ArgumentId& id, const size_t range)
      * Sets validation range for the specified argument. The entire argument is validated by default.
      * @param id Id of argument for which the validation range will be set. Only not read-only vector arguments can be validated.
      * @param range Number of argument elements which will be validated, starting from the first element.
      */
    void SetValidationRange(const ArgumentId& id, const size_t range);

    /** @fn void SetValueComparator(const ArgumentId& id, ValueComparator comparator);
      * Sets value comparator for the specified kernel argument. Arguments with custom data type cannot be compared using built-in
      * comparison operators and require user to provide a comparator. Comparator can also be optionally added for arguments with
      * built-in data types.
      * @param id Id of argument for which the comparator will be set. Only not read-only vector arguments can be validated.
      * @param comparator Function which receives two elements with data type matching the type of specified kernel argument and
      * returns true if the elements are equal. Returns false otherwise.
      */
    void SetValueComparator(const ArgumentId& id, ValueComparator comparator);

    /** @fn void SetReferenceComputation(const ArgumentId& id, ReferenceComputation computation)
      * Sets reference computation for the specified argument. Reference computation output will be compared to tuned kernel output
      * in order to ensure correctness of computation.
      * @param id Id of argument for which reference computation will be set. Only not read-only vector arguments can be validated.
      * @param computation Function which receives memory buffer on input where it stores its computed reference result. The size
      * of buffer matches the size of kernel argument in bytes. If a custom validation range was set, the size of buffer matches
      * the specified range.
      */
    void SetReferenceComputation(const ArgumentId& id, ReferenceComputation computation);

    /** @fn void SetReferenceKernel(const ArgumentId& id, const KernelId referenceId, const KernelConfiguration& configuration,
      * const KernelDimensions& dimensions = {})
      * Sets reference kernel for the specified argument. Reference kernel output will be compared to tuned kernel output in order
      * to ensure correctness of computation. Reference kernel uses only specified configuration.
      * @param id Id of argument for which reference kernel will be set. Only not read-only vector arguments can be validated.
      * @param referenceId Id of reference kernel.
      * @param configuration Configuration under which the reference kernel will be launched to produce reference output. This is
      * useful if the kernel has a configuration which is known to produce correct results.
      * @param dimensions Global and local sizes with which the reference kernel will be launched. If no dimensions are specified
      * for some definition, the sizes specified during its addition will be used.
      */
    void SetReferenceKernel(const ArgumentId& id, const KernelId referenceId, const KernelConfiguration& configuration,
        const KernelDimensions& dimensions = {});

    /** @fn void SetReferenceArgument(const ArgumentId& id, const ArgumentId& referenceId)
      * Sets reference argument for the specified argument. Reference argument data will be compared to tuned kernel output in order
      * to ensure correctness of computation.
      * @param id Id of argument for which the reference argument will be set. Only not read-only vector arguments can be validated.
      * @param referenceId Id of the reference argument. Only vector arguments can be set as a reference.
      */
    void SetReferenceArgument(const ArgumentId& id, const ArgumentId& referenceId);

    /** @fn std::vector<KernelResult> Tune(const KernelId id, std::unique_ptr<StopCondition> stopCondition = nullptr,
      * const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt)
      * Performs the tuning process for specified kernel. Creates configuration space based on combinations of provided kernel
      * parameters and constraints. The configurations will be launched in order that depends on the specified Searcher. Tuning
      * will end either when all configurations are explored or when the specified stop condition is fulfilled.
      * @param id Id of the tuned kernel.
      * @param stopCondition Condition which decides whether to continue the tuning process. If no condition is provided, tuning
      * will end when all configurations are explored. See StopCondition for more information.
      * @param preciseParams Optional parameters for precise measurement. If not provided, kernel is executed once per configuration.
      * If provided, each configuration is executed multiple times for more stable timing data. When KTT is built with power
      * measurement support (--power-usage, CUDA with NVML only), also collects power readings until they stabilize.
      * @return Vector of results containing information about kernel computation in specific configuration. See KernelResult for
      * more information.
      */
    std::vector<KernelResult> Tune(const KernelId id, std::unique_ptr<StopCondition> stopCondition = nullptr,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt);

    /** @fn std::vector<KernelResult> Tune(const KernelId id, const KernelDimensions& dimensions,
      * std::unique_ptr<StopCondition> stopCondition = nullptr,
      * const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt)
      * Performs the tuning process for specified kernel. Creates configuration space based on combinations of provided kernel
      * parameters and constraints. The configurations will be launched in order that depends on the specified Searcher. Tuning
      * will end either when all configurations are explored or when the specified stop condition is fulfilled.
      * @param id Id of the tuned kernel.
      * @param dimensions Global and local sizes with which the kernel will be launched. If no dimensions are specified for some
      * definition, the sizes specified during its addition will be used.
      * @param stopCondition Condition which decides whether to continue the tuning process. If no condition is provided, tuning
      * will end when all configurations are explored. See StopCondition for more information.
      * @param preciseParams Optional parameters for precise measurement. If not provided, kernel is executed once per configuration.
      * If provided, each configuration is executed multiple times for more stable timing data. When KTT is built with power
      * measurement support (--power-usage, CUDA with NVML only), also collects power readings until they stabilize.
      * @return Vector of results containing information about kernel computation in specific configuration. See KernelResult for
      * more information.
      */
    std::vector<KernelResult> Tune(const KernelId id, const KernelDimensions& dimensions,
        std::unique_ptr<StopCondition> stopCondition = nullptr,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt);

    /** @fn std::vector<KernelResult> TuneOptions(const KernelId id, const KernelConfiguration& baseConfiguration,
      * std::unique_ptr<StopCondition> stopCondition = nullptr,
      * const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt)
      * Works simiraliry to Tune(), but is used for tuning compiler options separately.
      * These options can be added through function AddSeparateCompilerParameter().
      * @param id Id of the tuned kernel.
      * @param baseConfiguration Configuration on top of which compiler options will be tuned.
      * @param stopCondition Condition which decides whether to continue the tuning process. If no condition is provided, tuning
      * will end when all configurations are explored. See StopCondition for more information.
      * @param preciseParams Optional parameters for precise measurement. If not provided, kernel is executed once per configuration.
      * If provided, each configuration is executed multiple times for more stable timing data. When KTT is built with power
      * measurement support (--power-usage, CUDA with NVML only), also collects power readings until they stabilize.
      * @return Vector of results containing information about kernel computation in specific configuration. See KernelResult for
      * more information.
      */
    std::vector<KernelResult> TuneOptions(const KernelId id, const KernelConfiguration& baseConfiguration,
        std::unique_ptr<StopCondition> stopCondition = nullptr,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt);

    /** @fn std::vector<KernelResult> TuneOptions(const KernelId id, const KernelConfiguration& baseConfiguration,
      * const KernelDimensions& dimensions, std::unique_ptr<StopCondition> stopCondition = nullptr,
      * const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt)
      * Works simiraliry to Tune(), but is used for tuning compiler options separately.
      * These options can be added through function AddSeparateCompilerParameter().
      * @param id Id of the tuned kernel.
      * @param baseConfiguration Configuration on top of which compiler options will be tuned.
      * @param dimensions Global and local sizes with which the kernel will be launched. If no dimensions are specified for some
      * definition, the sizes specified during its addition will be used.
      * @param stopCondition Condition which decides whether to continue the tuning process. If no condition is provided, tuning
      * will end when all configurations are explored. See StopCondition for more information.
      * @param preciseParams Optional parameters for precise measurement. If not provided, kernel is executed once per configuration.
      * If provided, each configuration is executed multiple times for more stable timing data. When KTT is built with power
      * measurement support (--power-usage, CUDA with NVML only), also collects power readings until they stabilize.
      * @return Vector of results containing information about kernel computation in specific configuration. See KernelResult for
      * more information.
      */
    std::vector<KernelResult> TuneOptions(const KernelId id, const KernelConfiguration& baseConfiguration,
        const KernelDimensions& dimensions, std::unique_ptr<StopCondition> stopCondition = nullptr,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt);

    /** @fn KernelResult TuneIteration(const KernelId id, const std::vector<BufferOutputDescriptor>& output,
      * const bool recomputeReference = false, const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt)
      * Performs one step of the tuning process for specified kernel. When this method is called for the kernel for the first time,
      * it creates configuration space based on combinations of provided kernel parameters and constraints. Each time this method
      * is called, it launches a single kernel configuration. If all configurations were already launched, it runs kernel using the
      * best configuration. Output data can be retrieved by providing output descriptors. Allows control over recomputation of
      * reference output.
      * @param id Id of the tuned kernel.
      * @param output User-provided memory locations for kernel arguments which should be retrieved. See BufferOutputDescriptor for
      * more information.
      * @param recomputeReference Flag which controls whether recomputation of reference output should be performed or not. Useful
      * if kernel data between individual method invocations change.
      * @param preciseParams Optional parameters for precise measurement. If not provided, kernel is executed once per configuration.
      * If provided, each configuration is executed multiple times for more stable timing data. When KTT is built with power
      * measurement support (--power-usage, CUDA with NVML only), also collects power readings until they stabilize.
      * @return Result containing information about kernel computation in specific configuration. See KernelResult for more
      * information.
      */
    KernelResult TuneIteration(const KernelId id, const std::vector<BufferOutputDescriptor>& output,
        const bool recomputeReference = false, const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt);

    /** @fn KernelResult TuneIteration(const KernelId id, const KernelDimensions& dimensions,
      * const std::vector<BufferOutputDescriptor>& output, const bool recomputeReference = false,
      * const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt)
      * Performs one step of the tuning process for specified kernel. When this method is called for the kernel for the first time,
      * it creates configuration space based on combinations of provided kernel parameters and constraints. Each time this method
      * is called, it launches a single kernel configuration. If all configurations were already launched, it runs kernel using the
      * best configuration. Output data can be retrieved by providing output descriptors. Allows control over recomputation of
      * reference output.
      * @param id Id of the tuned kernel.
      * @param dimensions Global and local sizes with which the kernel will be launched. If no dimensions are specified for some
      * definition, the sizes specified during its addition will be used.
      * @param output User-provided memory locations for kernel arguments which should be retrieved. See BufferOutputDescriptor for
      * more information.
      * @param recomputeReference Flag which controls whether recomputation of reference output should be performed or not. Useful
      * if kernel data between individual method invocations change.
      * @param preciseParams Optional parameters for precise measurement. If not provided, kernel is executed once per configuration.
      * If provided, each configuration is executed multiple times for more stable timing data. When KTT is built with power
      * measurement support (--power-usage, CUDA with NVML only), also collects power readings until they stabilize.
      * @return Result containing information about kernel computation in specific configuration. See KernelResult for more
      * information.
      */
    KernelResult TuneIteration(const KernelId id, const KernelDimensions& dimensions, const std::vector<BufferOutputDescriptor>& output,
        const bool recomputeReference = false, const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt);

    /** @fn std::vector<KernelResult> SimulateKernelTuning(const KernelId id, const std::vector<KernelResult>& results,
      * const uint64_t iterations = 0)
      * Performs simulated tuning process for the specified kernel. The kernel is not tuned, execution times are read from the
      * provided results. Creates configuration space based on combinations of provided kernel parameters and constraints. The
      * configurations will be launched in order that depends on specified Searcher. This method can be used to test behaviour
      * and performance of newly implemented searchers. The provided results should correspond to the results output by the same
      * kernel during regular tuning.
      * @deprecated Use SimulateTuning() method instead.
      * @param id Id of the kernel for simulated tuning.
      * @param results Results from which the kernel execution times will be retrieved.
      * @param iterations Number of iterations performed. If equal to 0, search of the entire tuning space is performed.
      * @return Vector of results for configurations chosen by the searcher during simulated tuning.
      */
    [[deprecated("Use SimulateTuning() method instead.")]] std::vector<KernelResult> SimulateKernelTuning(const KernelId id,
        const std::vector<KernelResult>& results, const uint64_t iterations = 0);

    /** @fn std::vector<KernelResult> SimulateTuning(const KernelId id, const std::vector<KernelResult>& results,
      * std::unique_ptr<StopCondition> stopCondition = nullptr)
      * Performs simulated tuning process for the specified kernel. The kernel is not tuned, execution times are read from the
      * provided results. Creates configuration space based on combinations of provided kernel parameters and constraints. The
      * configurations will be launched in order that depends on specified Searcher. This method can be used to test behaviour
      * and performance of newly implemented searchers. The provided results should correspond to the results that were created
      * by the same kernel during regular tuning.
      * @param id Id of the kernel for simulated tuning.
      * @param results Results from which the kernel execution times will be retrieved.
      * @param stopCondition Condition which decides whether to continue the tuning process. If no condition is provided, simulated
      * tuning will end when all configurations are explored. See StopCondition for more information.
      * @return Vector of results for configurations chosen by the searcher during simulated tuning.
      */
    std::vector<KernelResult> SimulateTuning(const KernelId id, const std::vector<KernelResult>& results,
        std::unique_ptr<StopCondition> stopCondition = nullptr);

    /** @fn void SetSearcher(const KernelId id, std::unique_ptr<Searcher> searcher)
      * Sets searcher which will be used during kernel tuning. If no searcher is specified, DeterministicSearcher will be used.
      * Searchers which explore the configuration space randomly can be given a seed which makes the sequence of random numbers
      * they draw reproducible. See Searcher::SetSeed method for more information.
      * @param id Id of kernel for which searcher will be set.
      * @param searcher Searcher which decides which kernel configuration will be launched next. See Searcher for more information.
      */
    void SetSearcher(const KernelId id, std::unique_ptr<Searcher> searcher);

    /** @fn void SetProfileBasedSearcher(const KernelId id, const std::string& modelPath, const bool useBuiltinModule = true, const uint batchSize = 5, const uint neighborSize = 100, const uint randomSize = 10, const std::optional<uint64_t> seed = std::nullopt)
      * Sets profile-based searcher to be used during kernel tuning. This is special method for profile-based searcher, for other searchers, use SetSearcher.
      * @param id Id of kernel for which searcher will be set.
      * @param modelPath Path to a ML model file containing trained model for the tuned kernel.
      * @param useBuiltinModule Toggles usage of built-in profile-based searcher module. If set to false, the built-in module will not be used,
      * making it possible to use externally modified version of module which is useful for debugging.
      * @param batchSize number of configurations from which the fastest one is profiled. Default value also needs to be changed in TuningLoader/Commands/SearcherCommand.cpp
      * @param neighborSize number of neighboring configurations that are used for batch selection. Default value also needs to be changed in TuningLoader/Commands/SearcherCommand.cpp
      * @param randomSize number of random configurations that are used for batch selection. Default value also needs to be changed in TuningLoader/Commands/SearcherCommand.cpp
      * @param seed Optional seed for the source of randomness used by the searcher. See Searcher::SetSeed method for more information. Note that the seed
      * makes the sequence of random numbers drawn by the searcher reproducible, but it does not make the tuning process deterministic, because the searcher
      * also bases its decisions on profiling counters and kernel durations measured during tuning, which fluctuate between tuning runs.
      */
    void SetProfileBasedSearcher(const KernelId id, const std::string& modelPath, const bool useBuiltinModule = true, const uint batchSize = 5, const uint neighborSize = 100, const uint randomSize = 10, const std::optional<uint64_t> seed = std::nullopt);

    /** @fn void SetRefinementParameters(const KernelId id, const RefinementParameters& parameters)
      * Sets refinement phase parameters for the specified kernel during dynamic tuning.
      * Refinement is implicitly turned off, has to be called before tuning or else the previous configurations won't be taken inttoo consideration.
      * @param id Id of kernel for which the refinement parameters will be set.
      * @param parameters Parameters controlling top candidates selection and repeated measurements.
      */
    void SetRefinementParameters(const KernelId id, const RefinementParameters& parameters);

    /** @fn void FinishExploration(const KernelId id)
      * Ends the exploration phase for the specified kernel early and transitions to the refinement phase (if configured)
      * or directly to the finished phase.
      * @param id Id of kernel whose exploration phase will be finished.
      */
    void FinishExploration(const KernelId id);

    /** @fn void ResumeExploration(const KernelId id)
      * Resumes exploration of the specified kernel after it was finished by FinishExploration. The refinement winner becomes
      * the best configuration and only the refined candidates are kept for the next refinement.
      * @param id Id of kernel whose exploration will be resumed.
      */
    void ResumeExploration(const KernelId id);

    /** @fn void RepeatRefinement(const KernelId id)
      * Repeats the last finished refinement of the specified kernel with the same candidates. Only new measurements are
      * used to select the winner, the previous winner remains the best configuration until the refinement finishes.
      * @param id Id of kernel whose refinement will be repeated.
      */
    void RepeatRefinement(const KernelId id);

    /** @fn TuningPhase GetTuningPhase(const KernelId id) const
      * Returns the current dynamic tuning phase for the specified kernel.
      * @param id Id of kernel for which the tuning phase will be retrieved.
      * @return Current tuning phase of the specified kernel. See ::TuningPhase for more information.
      */
    TuningPhase GetTuningPhase(const KernelId id) const;

    /** @fn void InitializeConfigurationData(const KernelId id)
      * Generates configuration space and initializes searcher for the specified kernel.
      * @param id Id of kernel whose configuration data will be initialized.
      */
    void InitializeConfigurationData(const KernelId id);

    /** @fn void ClearConfigurationData(const KernelId id)
      * Resets searcher and clears generated configurations for the specified kernel.
      * @param id Id of kernel whose configuration data will be cleared.
      */
    void ClearConfigurationData(const KernelId id);

    /** @fn void ClearData(const KernelId id)
      * Resets tuning process and clears generated configurations for the specified kernel.
      * @deprecated Use ClearConfigurationData() method instead.
      * @param id Id of kernel whose data will be cleared.
      */
    [[deprecated("Use ClearConfigurationData() method instead.")]] void ClearData(const KernelId id);

    /** @fn uint64_t GetConfigurationsCount(const KernelId id) const
      * Returns the total number of configurations for specified kernel. Valid number will be returned only if configuration data was
      * already initialized for the corresponding kernel (e.g., InitializeConfigurationData, TuneIteration, Tune was called beforehand).
      * @param id Id of kernel for which the total number of configurations will be returned.
      * @return Total number of configurations for specified kernel
      */
    uint64_t GetConfigurationsCount(const KernelId id) const;

    /** @fn KernelConfiguration GetBestConfiguration(const KernelId id) const
      * Returns the best configuration found for specified kernel. Valid configuration will be returned only if kernel tuning was
      * already performed for the corresponding kernel (e.g., TuneIteration was called at least once).
      * @param id Id of kernel for which the best configuration will be returned.
      * @return Best configuration for the specified kernel. See KernelConfiguration for more information.
      */
    KernelConfiguration GetBestConfiguration(const KernelId id) const;

    /** @fn KernelConfiguration CreateConfiguration(const KernelId id, const ParameterInput& parameters) const
      * Creates and returns configuration for the specified kernel based on provided parameters and their values.
      * @param id Id of kernel for which the configuration will be created.
      * @param parameters Vector of parameter names and their values from which the configuration is generated. If certain
      * parameters are omitted, their first specified values are added to the configuration.
      * @return Configuration created based on the specified input. See KernelConfiguration for more information.
      */
    KernelConfiguration CreateConfiguration(const KernelId id, const ParameterInput& parameters) const;

    /** @fn std::string GetKernelSource(const KernelId id, const KernelConfiguration& configuration) const
      * Returns kernel source with preprocessor definitions for the specified kernel based on provided configuration. Valid source
      * is returned only for kernels with single definition.
      * @param id Id of kernel for which the source is returned.
      * @param configuration Kernel configuration for which the source will be generated. See KernelConfiguration for more
      * information.
      * @return Kernel source with preprocessor definitions for the specified kernel based on provided configuration.
      */
    std::string GetKernelSource(const KernelId id, const KernelConfiguration& configuration) const;

    /** @fn std::string GetKernelDefinitionSource(const KernelDefinitionId id, const KernelConfiguration& configuration) const
      * Returns kernel source with preprocessor definitions for the specified kernel definition based on provided configuration.
      * @param id Id of kernel definition for which the source is returned.
      * @param configuration Kernel configuration for which the source will be generated. See KernelConfiguration for more
      * information.
      * @return Kernel definition source with preprocessor definitions for the specified kernel based on provided configuration.
      */
    std::string GetKernelDefinitionSource(const KernelDefinitionId id, const KernelConfiguration& configuration) const;

    /** @fn ktt::db::TuningInfo GetDatabaseTuningInfo(const KernelId id) const
      * Collects the information about a kernel and the current device that is needed to save or query its tuning
      * results in the KTT database. Computes the fingerprints identifying the kernel's tuning space (kernel source,
      * tuning parameters and the whole configuration space) and captures the properties of the currently active
      * device (name, type, vendor, compute API and API-specific details such as OpenCL/Vulkan extensions or CUDA
      * compute capability). The returned value is the descriptor passed to the ktt::db::Database methods, e.g.
      * SaveResults, SimpleGetBestResults or GetBestResults. The inputData field is left empty and may be filled in
      * by the caller before saving.
      * @param id Id of kernel for which the tuning information is collected.
      * @return TuningInfo holding the tuning space fingerprints and current device info for the specified kernel.
      * See ktt::db::TuningInfo for more information.
      */
    ktt::db::TuningInfo GetDatabaseTuningInfo(const KernelId id) const;

    /** @fn std::vector<ktt::db::SourceDefinition> GetKernelSources(const KernelId id) const
      * Returns the name and source code of each definition of a kernel, in the order of the kernel's definitions.
      * These are exactly the sources the kernel fingerprint returned by GetDatabaseTuningInfo is computed from, so
      * they can be uploaded to a ktt-db server with ktt::db::RemoteDatabase::SaveSourceCode.
      * @param id Id of kernel whose definitions are returned.
      * @return Name and source of each kernel definition. Empty if the kernel does not exist (the error is logged).
      */
    std::vector<ktt::db::SourceDefinition> GetKernelSources(const KernelId id) const;

    /** @fn static void SetTimeUnit(const TimeUnit unit)
      * Sets time unit used for printing of results. Default time unit is milliseconds.
      * @param unit Time unit which will be used for printing of results. See ::TimeUnit for more information.
      */
    static void SetTimeUnit(const TimeUnit unit);

    /** @fn KernelResult GetBestResult(const std::vector<KernelResult>& results) const
      * Get best kernel result.
      * @param results Results which will be searched.
      */
    KernelResult GetBestResult(const std::vector<KernelResult>& results) const;

    /** @fn void SaveResults(const std::vector<KernelResult>& results, const std::string& filePath, const OutputFormat format,
      * const UserData& data = {}) const
      * Saves specified kernel results to the specified file.
      * @param results Results which will be saved.
      * @param filePath File where the results will be saved. The file extension is added automatically based on the specified
      * format.
      * @param format Format in which the results are saved. See ::OutputFormat for more information.
      * @param data User data which will be saved into the file together with results.
      */
    void SaveResults(const std::vector<KernelResult>& results, const std::string& filePath, const OutputFormat format,
        const UserData& data = {}) const;

    /** @fn std::vector<KernelResult> LoadResults(const std::string& filePath, const OutputFormat format) const
      * Loads kernel results from the specified file. The file must be previously created by the tuner method SaveResults() with
      * corresponding output format.
      * @param filePath File from which the results will be loaded. The file extension is added automatically based on the
      * specified format.
      * @param format Format in which the results are stored. See ::OutputFormat for more information.
      * @return Results loaded from the file.
      */
    std::vector<KernelResult> LoadResults(const std::string& filePath, const OutputFormat format) const;

    /** @fn std::vector<KernelResult> LoadResults(const std::string& filePath, const OutputFormat format, UserData& data) const
      * Loads kernel results from the specified file. The file must be previously created by the tuner method SaveResults() with
      * corresponding output format.
      * @param filePath File from which the results will be loaded. The file extension is added automatically based on the
      * specified format.
      * @param format Format in which the results are stored. See ::OutputFormat for more information.
      * @param data User data which will be loaded from the file together with results.
      * @return Results loaded from the file.
      */
    std::vector<KernelResult> LoadResults(const std::string& filePath, const OutputFormat format, UserData& data) const;

    /** @fn QueueId AddComputeQueue(ComputeQueue queue)
      * Adds the specified compute queue to the tuner. New queues can only be added if tuner was initialized with compute API
      * initializer.
      * @param queue Queue which will be added. The queue should be tied to the context specified inside compute API initializer.
      * @return Id assigned to queue by the tuner.
      */
    QueueId AddComputeQueue(ComputeQueue queue);

    /** @fn void RemoveComputeQueue(const QueueId id)
      * Removes the specified compute queue from the tuner. Only queues added by user can be removed.
      * @param id Id of compute queue which will be removed.
      */
    void RemoveComputeQueue(const QueueId id);

    /** @fn void WaitForComputeAction(const ComputeActionId id)
      * Blocks until the specified compute action is finished.
      * @param id Id of compute action to wait for.
      */
    void WaitForComputeAction(const ComputeActionId id);

    /** @fn void WaitForTransferAction(const TransferActionId id)
      * Blocks until the specified buffer transfer action is finished.
      * @param id Id of transfer action to wait for.
      */
    void WaitForTransferAction(const TransferActionId id);

    /** @fn void SynchronizeQueue(const QueueId id)
      * Blocks until all commands submitted to the specified KTT device queue are completed.
      * @param id Id of queue which will be synchronized.
      */
    void SynchronizeQueue(const QueueId id);

    /** @fn void SynchronizeQueues()
      * Blocks until all commands submitted to all KTT device queues are completed.
      */
    void SynchronizeQueues();

    /** @fn void SynchronizeDevice()
      * Blocks until all commands submitted to KTT device are completed.
      */
    void SynchronizeDevice();

    /** @fn void Synchronize()
      * Blocks until all commands submitted to KTT device are completed.
      * @deprecated Use SynchronizeDevice() or SynchronizeQueues() method instead.
      */
    [[deprecated("Use SynchronizeDevice() or SynchronizeQueues() method instead.")]] void Synchronize();

    /** @fn void SetProfilingCounters(const std::vector<std::string>& counters)
      * Specifies profiling counters that will be collected during kernel profiling. Note that not all profiling counters are
      * available on all devices.
      * For the list of old CUDA CUPTI profiling counters, see: https://docs.nvidia.com/cupti/Cupti/r_main.html#metrics-reference
      * For the list of new CUDA CUPTI profiling counters, see: https://docs.nvidia.com/cupti/Cupti/r_main.html#r_host_raw_metrics_api
      * For the list of AMD GPA profiling counters, see: https://gpuperfapi.readthedocs.io/en/latest/counters.html
      * @param counters Names of counters that will be collected during kernel profiling.
      */
    void SetProfilingCounters(const std::vector<std::string>& counters);

    /** @fn void SetCompilerOptions(const std::string& options, const bool overrideDefault = false)
      * Sets compute API compiler options to specified options. There are no default options for OpenCL backend. By default for
      * CUDA backend, the compiler option "--gpu-architecture=compute_xx" is added, where `xx` is the compute capability retrieved
      * from the device.
      * For the list of OpenCL compiler options, see: https://www.khronos.org/registry/OpenCL/sdk/1.2/docs/man/xhtml/clBuildProgram.html
      * For the list of CUDA compiler options, see: http://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#nvcc-command-options
      * @param options Compute API compiler options. If multiple options are used, they need to be separated by a single space character.
      * @param overrideDefault If false, the default options will be applied in addition to the specified options. If true, no default
      * options will be applied.
      */
    void SetCompilerOptions(const std::string& options, const bool overrideDefault = false);

    /** @fn std::string GetCompilerOptions()
      * Returns the currently set compute API compiler options.
      * @return Currently set compiler options.
      */
    std::string GetCompilerOptions();

    /** @fn void AddCompilerOptions(const std::string& options)
      * Adds the specified options to the currently set compute API compiler options. The options are automatically prepended with a single
      * space character.
      * @param options Compiler options that will be appended.
      */
    void AddCompilerOptions(const std::string& options);

    /** @fn void SetCompiler(const std::string& compiler)
      * Sets the compiler executable to use for kernel compilation. This is only supported for the C++ backend.
      * For CUDA, OpenCL, and Vulkan backends, this method will throw an exception since they use built-in compilers.
      * Default compiler for C++ backend is "g++".
      * @param compiler Path or name of the compiler executable (e.g., "g++", "clang++", "/usr/bin/clang++").
      */
    void SetCompiler(const std::string& compiler);

    /** @fn void SetGlobalSizeType(const GlobalSizeType type)
      * Sets global size specification type to specified compute API style. In OpenCL, NDrange size is specified as number
      * of work-items in a work-group multiplied by number of work-groups. In CUDA, grid size is specified as number of blocks.
      * This method makes it possible to use OpenCL style in CUDA and vice versa. Default global size type is the one corresponding
      * to the compute API used by the tuner.
      * @param type Global size type which will be set for tuner. See ::GlobalSizeType for more information.
      */
    void SetGlobalSizeType(const GlobalSizeType type);

    /** @fn void SetAutomaticGlobalSizeCorrection(const bool flag)
      * Toggles automatic correction for kernel global size, which ensures that global size in each dimension is always a multiple
      * of local size in corresponding dimension. Performs a roundup to the nearest higher multiple. Automatic global size correction
      * is disabled by default. Note that automatic global size correction works only if global size type is set to OpenCL.
      * @param flag If true, automatic global size correction will be enabled. It will be disabled otherwise.
      */
    void SetAutomaticGlobalSizeCorrection(const bool flag);

    /** @fn void SetKernelCacheCapacity(const uint64_t capacity)
      * Sets capacity of compiled kernel cache used by the tuner. The cache contains recently compiled kernels which are prepared
      * to be launched immediately, eliminating compilation overhead. Using the cache can significantly improve tuner performance
      * during online tuning or iterative kernel running with custom KernelLauncher. Default cache size is 10.
      * @param capacity Controls kernel cache capacity. If zero, kernel cache is completely disabled.
      */
    void SetKernelCacheCapacity(const uint64_t capacity);

    /** @fn std::vector<PlatformInfo> GetPlatformInfo() const
      * Retrieves detailed information about all available platforms. See PlatformInfo for more information.
      * @return Information about all available platforms.
      */
    std::vector<PlatformInfo> GetPlatformInfo() const;

    /** @fn std::vector<DeviceInfo> GetDeviceInfo(const PlatformIndex platform) const
      * Retrieves detailed information about all available devices on the specified platform. See DeviceInfo for more information.
      * @param platform Index of platform for which the device information will be retrieved.
      * @return Information about all available devices on the specified platform.
      */
    std::vector<DeviceInfo> GetDeviceInfo(const PlatformIndex platform) const;

    /** @fn DeviceInfo GetCurrentDeviceInfo() const
      * Retrieves detailed information about device used by the tuner. See DeviceInfo for more information.
      * @return Information about device used by the tuner.
      */
    DeviceInfo GetCurrentDeviceInfo() const;

     /** @fn static void SetLoggingLevel(const LoggingLevel level)
       * Sets logging level for tuner. Default logging level is info.
       * @param level Logging level which will be used by tuner. See ::LoggingLevel for more information.
       */
    static void SetLoggingLevel(const LoggingLevel level);

    /** @fn static LoggingLevel GetLoggingLevel()
      * Retrieves logging level currently used by tuner.
      * @return Logging level currently used by tuner. See ::LoggingLevel for more information.
      */
    static LoggingLevel GetLoggingLevel();

    /** @fn static void SetLoggingTarget(std::ostream& outputTarget)
      * Sets the target for info messages logging to specified output stream. Default logging target is `std::clog`.
      * @param outputTarget Location where tuner info messages will be printed.
      */
    static void SetLoggingTarget(std::ostream& outputTarget);

    /** @fn static void SetLoggingTarget(const std::string& filePath)
      * Sets the target for info messages logging to specified file. Default logging target is `std::clog`.
      * @param filePath Path to file where tuner info messages will be printed.
      */
    static void SetLoggingTarget(const std::string& filePath);

private:
    std::unique_ptr<TunerCore> m_Tuner;

    KTT_VIRTUAL_API ArgumentId AddArgumentWithReferencedData(const size_t elementSize, const ArgumentDataType dataType,
        const ArgumentMemoryLocation memoryLocation, const ArgumentAccessType accessType, const ArgumentMemoryType memoryType,
        const ArgumentManagementType managementType, void* data, const size_t dataSize, const ArgumentId& customId = "");
    KTT_VIRTUAL_API ArgumentId AddArgumentWithOwnedData(const size_t elementSize, const ArgumentDataType dataType,
        const ArgumentMemoryLocation memoryLocation, const ArgumentAccessType accessType, const ArgumentMemoryType memoryType,
        const ArgumentManagementType managementType, const void* data, const size_t dataSize, const ArgumentId& customId = "",
        const std::string& symbolName = "");
    KTT_VIRTUAL_API ArgumentId AddUserArgument(ComputeBuffer buffer, const size_t elementSize, const ArgumentDataType dataType,
        const ArgumentMemoryLocation memoryLocation, const ArgumentAccessType accessType, const size_t dataSize,
        const ArgumentId& customId = "");
    KTT_VIRTUAL_API void AddParameterInternal(const KernelId id, const std::string& name, const std::vector<ParameterValue>& values,
        const std::string& group, const bool isCompilerParameter);

    template <typename T>
    ArgumentDataType DeriveArgumentDataType() const;
};

} // namespace ktt

#include <Tuner.inl>
