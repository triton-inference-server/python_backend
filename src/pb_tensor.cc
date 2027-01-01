// Copyright 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#ifdef TRITON_ENABLE_GPU
#include <cuda.h>
#endif  // TRITON_ENABLE_GPU

#ifdef TRITON_PB_STUB
#include "pb_stub.h"
#include "pb_stub_utils.h"
namespace py = pybind11;
#endif
#include "pb_tensor.h"

// WAR for undefined ssize_t on Windows: https://stackoverflow.com/a/35368387
#if defined(_MSC_VER)
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#endif

#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace triton { namespace backend { namespace python {

// Alignment of the inline data of a tensor. Element alignment (at most 8
// bytes) is what NumPy views and DLPack consumers need; 16 bytes also suits
// vectorized loads.
constexpr std::size_t kInlineDataAlignment = 16;
// The offset is relative to the object returned by
// SharedMemoryManager::Construct(), which is aligned if both the allocator's
// blocks and the ownership header before the object are.
static_assert(
    bi::managed_external_buffer::segment_manager::memory_algorithm::Alignment %
            kInlineDataAlignment ==
        0,
    "shared-memory blocks must be 16-byte aligned");
static_assert(
    sizeof(AllocatedShmOwnership) % kInlineDataAlignment == 0,
    "the shared-memory ownership header must keep objects 16-byte aligned");

// Offset of the PbMemory stored inline in a tensor's shared-memory block, after
// the name. Padding makes the tensor data that follows it 16-byte aligned
// whatever the name length. Tensors whose PbMemory is a separate block (GPU
// tensors, BLS outputs) keep their data at 8 bytes past a 16-byte boundary.
// The stub and the backend library must agree on this layout.
static std::size_t
InlineMemoryOffset(std::size_t name_end)
{
  std::size_t data_offset =
      (name_end + sizeof(MemoryShm) + kInlineDataAlignment - 1) /
      kInlineDataAlignment * kInlineDataAlignment;
  return data_offset - sizeof(MemoryShm);
}

#ifdef TRITON_PB_STUB
py::array
deserialize_bytes_tensor_cpp(const uint8_t* data, size_t data_size)
{
  if (data_size == 0) {
    py::module numpy = py::module::import("numpy");
    return numpy.attr("empty")(0, py::dtype("object"));
  }

  // First pass: count the number of strings and calculate total size
  size_t offset = 0;
  size_t num_strings = 0;
  size_t total_string_size = 0;

  while (offset < data_size) {
    if (offset + 4 > data_size) {
      throw PythonBackendException(
          "Invalid bytes tensor data: incomplete length field");
    }

    // Read 4-byte length (little-endian)
    uint32_t length = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;

    if (offset + length > data_size) {
      throw PythonBackendException(
          "Invalid bytes tensor data: string extends beyond buffer");
    }

    num_strings++;
    total_string_size += length;
    offset += length;
  }

  // Create numpy array of objects using pybind11's numpy module
  py::module numpy = py::module::import("numpy");
  py::array result = numpy.attr("empty")(num_strings, py::dtype("object"));
  auto result_ptr = static_cast<PyObject**>(result.request().ptr);

  // Second pass: extract strings
  offset = 0;
  size_t string_index = 0;

  while (offset < data_size) {
    uint32_t length = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;

    // Create Python bytes object using pybind11
    py::bytes bytes_obj(reinterpret_cast<const char*>(data + offset), length);
    Py_INCREF(bytes_obj.ptr());  // Increment reference count
    result_ptr[string_index] = bytes_obj.ptr();
    string_index++;
    offset += length;
  }

  return result;
}

// NumPy dtype of a Triton dtype, built once per dtype. Equivalent to
// np.dtype(triton_to_numpy_type(dtype)). Leaked on purpose: it must not be
// destroyed after the interpreter finalizes. Callers hold the GIL: both run
// from Python, in as_numpy() and from_dlpack().
static const py::dtype&
CachedNumpyDtype(TRITONSERVER_DataType dtype)
{
  static auto* cache =
      new std::unordered_map<TRITONSERVER_DataType, py::dtype>();
  auto it = cache->find(dtype);
  if (it == cache->end()) {
    it =
        cache->emplace(dtype, py::dtype::from_args(triton_to_numpy_type(dtype)))
            .first;
  }
  return it->second;
}

PbTensor::PbTensor(const std::string& name, py::array& numpy_array)
    : name_(name)
{
  if (name == "") {
    throw PythonBackendException("Tensor name cannot be an empty string.");
  }

  dtype_ = numpy_to_triton_type(numpy_array.attr("dtype"));
  memory_type_ = TRITONSERVER_MEMORY_CPU;
  memory_type_id_ = 0;
  dl_managed_tensor_ = nullptr;

  bool is_contiguous =
      numpy_array.attr("data").attr("c_contiguous").cast<bool>();
  if (!is_contiguous) {
    py::module numpy = py::module::import("numpy");
    numpy_array = numpy.attr("ascontiguousarray")(numpy_array);
  }
  numpy_array_ = numpy_array;

  if (dtype_ == TRITONSERVER_TYPE_BYTES) {
    py::module triton_pb_utils =
        py::module::import("triton_python_backend_utils");
    py::array serialized =
        triton_pb_utils.attr("serialize_byte_tensor")(numpy_array);
    numpy_array_serialized_ = serialized;
    memory_ptr_ = serialized.request().ptr;
    byte_size_ = serialized.nbytes();
  } else {
    memory_ptr_ = numpy_array.request().ptr;
    byte_size_ = numpy_array.nbytes();
  }

  // Initialize tensor dimension
  size_t dims_count = numpy_array.ndim();

  const ssize_t* numpy_shape = numpy_array.shape();
  for (size_t i = 0; i < dims_count; i++) {
    dims_.push_back(numpy_shape[i]);
  }
}

PbTensor::PbTensor(
    const std::string& name, py::array& numpy_array,
    TRITONSERVER_DataType dtype)
    : name_(name)
{
  if (name == "") {
    throw PythonBackendException("Tensor name cannot be an empty string.");
  }

  if (numpy_to_triton_type(numpy_array.attr("dtype")) != dtype) {
    numpy_array = numpy_array.attr("view")(triton_to_numpy_type(dtype));
  }
  bool is_contiguous =
      numpy_array.attr("data").attr("c_contiguous").cast<bool>();
  if (!is_contiguous) {
    py::module numpy = py::module::import("numpy");
    numpy_array = numpy.attr("ascontiguousarray")(numpy_array);
  }
  numpy_array_ = numpy_array;

  if (dtype == TRITONSERVER_TYPE_BYTES) {
    py::module triton_pb_utils =
        py::module::import("triton_python_backend_utils");
    py::array serialized =
        triton_pb_utils.attr("serialize_byte_tensor")(numpy_array);
    numpy_array_serialized_ = serialized;
    memory_ptr_ = serialized.request().ptr;
    byte_size_ = serialized.nbytes();

  } else {
    memory_ptr_ = numpy_array.request().ptr;
    byte_size_ = numpy_array.nbytes();
  }
  memory_type_ = TRITONSERVER_MEMORY_CPU;
  dtype_ = dtype;

  // Initialize tensor dimension
  size_t dims_count = numpy_array.ndim();

  const ssize_t* numpy_shape = numpy_array.shape();
  for (size_t i = 0; i < dims_count; i++) {
    dims_.push_back(numpy_shape[i]);
  }
  memory_type_id_ = 0;
  dl_managed_tensor_ = nullptr;
}
#endif  // TRITON_PB_STUB

PbTensor::PbTensor(
    const std::string& name, const std::vector<int64_t>& dims,
    TRITONSERVER_DataType dtype, TRITONSERVER_MemoryType memory_type,
    int64_t memory_type_id, void* memory_ptr, uint64_t byte_size,
    DLManagedTensor* dl_managed_tensor,
    DLManagedTensorVersioned* dl_managed_tensor_versioned)
{
  if (name == "") {
    throw PythonBackendException("Tensor name cannot be an empty string.");
  }

  name_ = name;
  memory_ptr_ = memory_ptr;
  memory_type_ = memory_type;
  memory_type_id_ = memory_type_id;
  dtype_ = dtype;
  dims_ = dims;

#ifdef TRITON_PB_STUB
  if (memory_type_ == TRITONSERVER_MEMORY_CPU ||
      memory_type_ == TRITONSERVER_MEMORY_CPU_PINNED) {
    if (dtype == TRITONSERVER_TYPE_BF16) {
      // No native numpy representation for BF16. DLPack should be used instead.
      numpy_array_ = py::none();
    } else if (dtype != TRITONSERVER_TYPE_BYTES) {
      numpy_array_ =
          py::array(CachedNumpyDtype(dtype_), dims_, (void*)memory_ptr_);
    } else {
      py::object numpy_array = deserialize_bytes_tensor_cpp(
          static_cast<const uint8_t*>(memory_ptr_), byte_size_);
      numpy_array_ = numpy_array.attr("reshape")(dims_);
    }
  } else {
    numpy_array_ = py::none();
  }
#endif

  byte_size_ = byte_size;
  dl_managed_tensor_ = dl_managed_tensor;
  dl_managed_tensor_versioned_ = dl_managed_tensor_versioned;
}

bool
PbTensor::IsCPU() const
{
  if (memory_type_ == TRITONSERVER_MEMORY_CPU ||
      memory_type_ == TRITONSERVER_MEMORY_CPU_PINNED) {
    return true;
  } else {
    return false;
  }
}

TRITONSERVER_MemoryType
PbTensor::MemoryType() const
{
  return memory_type_;
}

int64_t
PbTensor::MemoryTypeId() const
{
  return memory_type_id_;
}

uint64_t
PbTensor::ByteSize() const
{
  return byte_size_;
}

const std::vector<int64_t>&
PbTensor::Dims() const
{
  return dims_;
}

void
PbTensor::SetMemory(std::unique_ptr<PbMemory>&& memory)
{
  pb_memory_ = std::move(memory);
  memory_type_ = pb_memory_->MemoryType();
  memory_type_id_ = pb_memory_->MemoryTypeId();
  byte_size_ = pb_memory_->ByteSize();
  memory_ptr_ = pb_memory_->DataPtr();
}

#ifdef TRITON_PB_STUB
void
delete_unused_dltensor(PyObject* dlp)
{
  if (PyCapsule_IsValid(dlp, "dltensor")) {
    DLManagedTensor* dl_managed_tensor =
        static_cast<DLManagedTensor*>(PyCapsule_GetPointer(dlp, "dltensor"));
    dl_managed_tensor->deleter(dl_managed_tensor);
  }
}


std::shared_ptr<PbTensor>
PbTensor::FromNumpy(const std::string& name, py::array& numpy_array)
{
  return std::make_shared<PbTensor>(name, numpy_array);
}

DLDeviceType
PbTensor::DeviceType()
{
  DLDeviceType device_type{};

  switch (memory_type_) {
    case TRITONSERVER_MEMORY_GPU:
      device_type = DLDeviceType::kDLCUDA;
      break;
    case TRITONSERVER_MEMORY_CPU:
      device_type = DLDeviceType::kDLCPU;
      break;
    case TRITONSERVER_MEMORY_CPU_PINNED:
      device_type = DLDeviceType::kDLCUDAHost;
      break;
  }

  return device_type;
}

py::capsule
PbTensor::DLPack(const py::object& stream)
{
  // Here external tensor requests PbTensor's `__dlpack__` method to provide
  // a PyCapsule. By the design of PbTensor, in a GPU case no pending work
  // is scheduled to work with PbTensor's data and we can simply pass
  // the capsule without a synchronization.
  return this->ToDLPack();
}

py::capsule
PbTensor::ToDLPack()
{
  if (dtype_ == TRITONSERVER_TYPE_BYTES) {
    throw PythonBackendException(
        "DLPack does not have support for string tensors.");
  }

  DLManagedTensor* dlpack_tensor = new DLManagedTensor;
  dlpack_tensor->dl_tensor.ndim = dims_.size();
  dlpack_tensor->dl_tensor.byte_offset = 0;
  dlpack_tensor->dl_tensor.data = memory_ptr_;
  dlpack_tensor->dl_tensor.shape = &dims_[0];
  dlpack_tensor->dl_tensor.strides = nullptr;
  dlpack_tensor->manager_ctx = this;
  dlpack_tensor->deleter = [](DLManagedTensor* m) {
    // We need to acquire GIL since the framework that deleted the dlpack tensor
    // may not have acquired GIL when calling this function.
    py::gil_scoped_acquire gil;
    if (m->manager_ctx == nullptr) {
      return;
    }

    PbTensor* tensor = reinterpret_cast<PbTensor*>(m->manager_ctx);
    py::handle tensor_handle = py::cast(tensor);
    tensor_handle.dec_ref();
    free(m);
  };

  PbTensor* tensor = reinterpret_cast<PbTensor*>(this);
  py::handle tensor_handle = py::cast(tensor);

  // Increase the reference count by one to make sure that the DLPack
  // representation doesn't become invalid when the tensor object goes out of
  // scope.
  tensor_handle.inc_ref();

  dlpack_tensor->dl_tensor.device.device_id = memory_type_id_;
  dlpack_tensor->dl_tensor.device.device_type = this->DeviceType();
  dlpack_tensor->dl_tensor.dtype = triton_to_dlpack_type(dtype_);

  return py::capsule(
      static_cast<void*>(dlpack_tensor), "dltensor", &delete_unused_dltensor);
}

std::pair<int32_t, int64_t>
PbTensor::DLPackDevice()
{
  return std::pair<int32_t, int64_t>(this->DeviceType(), memory_type_id_);
}

#endif  // TRITON_PB_STUB

void
PbTensor::DeleteDLPack()
{
  if (dl_managed_tensor_ != nullptr) {
    // The DLPack specification allows a NULL deleter.
    if (dl_managed_tensor_->deleter != nullptr) {
      dl_managed_tensor_->deleter(dl_managed_tensor_);
    }
    dl_managed_tensor_ = nullptr;
  }
  if (dl_managed_tensor_versioned_ != nullptr) {
    // The DLPack specification allows a NULL deleter.
    if (dl_managed_tensor_versioned_->deleter != nullptr) {
      dl_managed_tensor_versioned_->deleter(dl_managed_tensor_versioned_);
    }
    dl_managed_tensor_versioned_ = nullptr;
  }
}

std::unique_ptr<PbMemory>&
PbTensor::Memory()
{
  return pb_memory_;
}

#ifdef TRITON_PB_STUB
std::shared_ptr<PbTensor>
PbTensor::FromDLPack(const std::string& name, const py::object& tensor)
{
  if (name == "") {
    throw PythonBackendException("Tensor name cannot be an empty string.");
  }
  if (py::isinstance<py::capsule>(tensor)) {
    return FromDLPackCapsule(name, tensor);
  }

  if (!py::hasattr(tensor, "__dlpack__") ||
      !py::hasattr(tensor, "__dlpack_device__")) {
    throw PythonBackendException(
        "Provided tensor is not supported. Tensor must be a DLPack capsule \
        or have `__dlpack__` and `__dlpack_device__` attributes");
  }

  auto capsule_device_info =
      tensor.attr("__dlpack_device__")().cast<std::pair<int32_t, int64_t>>();
  if (capsule_device_info.first == DLDeviceType::kDLCUDA) {
#ifdef TRITON_ENABLE_GPU
    int current_device;
    cudaError_t err = cudaGetDevice(&current_device);
    auto stub = Stub::GetOrCreateInstance();
    if (err != cudaSuccess) {
      throw PythonBackendException("Failed to get current CUDA device id.");
    }
    ScopedSetDevice scoped_set_device(capsule_device_info.second);

    bool overridden = (current_device != capsule_device_info.second);
    cudaStream_t proxy_stream = stub->GetProxyStream(current_device);

    // Array API requirements for the stream argument:
    // stream = 1 the legacy default stream (in this case should
    // synchronize on CUDA stream 0)
    // For CPU, `stream=None` is the only accepted argument
    // according to array API. For GPU, when `stream=None`  producer
    // must assume the legacy default stream. Reference:
    // https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack__.html
    auto ptr_to_tensor = FromDLPackCapsule(
        name, tensor.attr("__dlpack__")(
                  py::arg("stream") =
                      py::int_(reinterpret_cast<int64_t>(proxy_stream))));

    // In case there is a pending job on the data, where this capsule
    // is pointing to, we need to wait for it to finish before returning
    // capsule.
    // We synchronize on the proxy stream explicitly since that what we
    // pass to external tensor's `__dlpack__` method.
    err = cudaStreamSynchronize(proxy_stream);
    if (err != cudaSuccess) {
      throw PythonBackendException(
          "Failed to synchronize CUDA device with id " +
          std::to_string(
              overridden ? capsule_device_info.second : current_device));
    }

    return ptr_to_tensor;
#else
    throw PythonBackendException(
        "DLPack capsule passed pointer to memory allocated on GPU device, \
          when GPU is not available");
#endif
  } else if (
      capsule_device_info.first != DLDeviceType::kDLCPU &&
      capsule_device_info.first != DLDeviceType::kDLCUDAHost) {
    throw PythonBackendException(
        "DLDevice type " + std::to_string(capsule_device_info.first) +
        " is not support by Python backend.");
  }

  // If data is located on a CPU, `stream=None` is the only accepted argument
  // according to array API.
  // Reference:
  // https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack__.html
  return FromDLPackCapsule(
      name, tensor.attr("__dlpack__")(py::arg("stream") = py::none()));
}

std::shared_ptr<PbTensor>
PbTensor::FromDLPackCapsule(
    const std::string& name, const py::capsule& dlpack_tensor)
{
  // A DLPack capsule is either legacy ("dltensor", holding DLManagedTensor) or
  // versioned ("dltensor_versioned", holding DLManagedTensorVersioned). The two
  // structs have different layouts, so the capsule name must be checked before
  // the pointer is dereferenced. A consumed capsule is renamed by its consumer
  // and must not be used again.
  static constexpr char kLegacyName[] = "dltensor";
  static constexpr char kVersionedName[] = "dltensor_versioned";

  const char* capsule_name = PyCapsule_GetName(dlpack_tensor.ptr());
  if (capsule_name == nullptr) {
    PyErr_Clear();
    throw PythonBackendException(
        "Unsupported DLPack capsule: the capsule has no name. Expected a "
        "capsule named 'dltensor' or 'dltensor_versioned'.");
  }

  DLManagedTensor* dl_managed_tensor = nullptr;
  DLManagedTensorVersioned* dl_managed_tensor_versioned = nullptr;
  DLTensor* dl_tensor = nullptr;
  const char* used_capsule_name = nullptr;
  if (std::strcmp(capsule_name, kLegacyName) == 0) {
    dl_managed_tensor = static_cast<DLManagedTensor*>(
        PyCapsule_GetPointer(dlpack_tensor.ptr(), kLegacyName));
    if (dl_managed_tensor == nullptr) {
      PyErr_Clear();
      throw PythonBackendException("DLPack capsule holds a null pointer.");
    }
    dl_tensor = &dl_managed_tensor->dl_tensor;
    used_capsule_name = "used_dltensor";
  } else if (std::strcmp(capsule_name, kVersionedName) == 0) {
    dl_managed_tensor_versioned = static_cast<DLManagedTensorVersioned*>(
        PyCapsule_GetPointer(dlpack_tensor.ptr(), kVersionedName));
    if (dl_managed_tensor_versioned == nullptr) {
      PyErr_Clear();
      throw PythonBackendException("DLPack capsule holds a null pointer.");
    }
    // Only the version field is safe to read when the major version differs.
    // The capsule is left unconsumed, so its producer still frees it.
    if (dl_managed_tensor_versioned->version.major != DLPACK_MAJOR_VERSION) {
      throw PythonBackendException(
          "Unsupported DLPack version " +
          std::to_string(dl_managed_tensor_versioned->version.major) + "." +
          std::to_string(dl_managed_tensor_versioned->version.minor) +
          ". Python backend supports DLPack major version " +
          std::to_string(DLPACK_MAJOR_VERSION) + ".");
    }
    // A Python backend tensor is writable, so read-only storage cannot be
    // imported without copying it.
    if (dl_managed_tensor_versioned->flags & DLPACK_FLAG_BITMASK_READ_ONLY) {
      throw PythonBackendException(
          "Read-only DLPack tensors are not supported by the Python backend. "
          "Pass a writable tensor or a copy.");
    }
    dl_tensor = &dl_managed_tensor_versioned->dl_tensor;
    used_capsule_name = "used_dltensor_versioned";
  } else {
    throw PythonBackendException(
        std::string("Unsupported DLPack capsule '") + capsule_name +
        "'. Expected a capsule named 'dltensor' or 'dltensor_versioned'. "
        "A consumed capsule cannot be reused.");
  }

  void* memory_ptr = dl_tensor->data;
  memory_ptr = reinterpret_cast<char*>(memory_ptr) + dl_tensor->byte_offset;

  int64_t* strides = dl_tensor->strides;

  int ndim = dl_tensor->ndim;
  std::vector<int64_t> dims(dl_tensor->shape, dl_tensor->shape + ndim);

  // Check if the input is contiguous and in C order
  if (strides != nullptr) {
    int64_t calculated_stride{1};
    bool is_contiguous_c_order = true;
    for (size_t i = 1; i < dims.size(); i++) {
      if (dims[ndim - i] != 1) {
        if (strides[ndim - i] != calculated_stride) {
          is_contiguous_c_order = false;
          break;
        }

        calculated_stride *= dims[ndim - i];
      }
    }

    if (!is_contiguous_c_order) {
      throw PythonBackendException(
          "DLPack tensor is not contiguous. Only contiguous DLPack "
          "tensors that are stored in C-Order are supported.");
    }
  }

  TRITONSERVER_MemoryType memory_type;
  int64_t memory_type_id;

  switch (dl_tensor->device.device_type) {
    case DLDeviceType::kDLCUDA:
      memory_type = TRITONSERVER_MEMORY_GPU;
      memory_type_id = dl_tensor->device.device_id;
      break;
    case DLDeviceType::kDLCPU:
      memory_type = TRITONSERVER_MEMORY_CPU;
      memory_type_id = 0;
      break;
    case DLDeviceType::kDLCUDAHost:
      memory_type = TRITONSERVER_MEMORY_CPU;
      memory_type_id = 0;
      break;
    default:
      throw PythonBackendException(
          "DLDevice type " + std::to_string(dl_tensor->device.device_type) +
          " is not support by Python backend.");
      break;
  }

  TRITONSERVER_DataType dtype = dlpack_to_triton_type(dl_tensor->dtype);

  // Calculate tensor size.
  uint64_t byte_size = 1;
  for (auto& dim : dims) {
    byte_size *= dim;
  }
  byte_size *= (dl_tensor->dtype.bits + 7) / 8;

  auto tensor = std::make_unique<PbTensor>(
      name, dims, dtype, memory_type, memory_type_id, memory_ptr, byte_size,
      dl_managed_tensor, dl_managed_tensor_versioned);
  // Take ownership only once the tensor exists. If construction throws, the
  // capsule is left unconsumed and its producer still frees it.
  PyCapsule_SetName(dlpack_tensor.ptr(), used_capsule_name);
  return tensor;
}
#endif  // TRITON_PB_STUB

PbTensor::~PbTensor() noexcept(false)
{
  pb_memory_.reset();
  DeleteDLPack();

#ifdef TRITON_PB_STUB
  {
    py::gil_scoped_acquire acquire;
    py::object numpy_array_local(std::move(numpy_array_));
    py::object numpy_array_serialized_local(std::move(numpy_array_serialized_));
  }
#endif
}

const std::string&
PbTensor::Name() const
{
  return name_;
}

#ifdef TRITON_PB_STUB
py::object
PbTensor::AsNumpy(const std::shared_ptr<PbTensor>& tensor)
{
  if (!tensor->IsCPU()) {
    throw PythonBackendException(
        "Tensor is stored in GPU and cannot be converted to NumPy.");
  }

  if (tensor->dtype_ == TRITONSERVER_TYPE_BF16) {
    throw PythonBackendException(
        "Tensor dtype is BF16 and cannot be converted to NumPy. Use "
        "to_dlpack() and from_dlpack() instead.");
  }

  if (!tensor->numpy_view_) {
    // A copy, a deserialized BYTES array or the array the tensor was created
    // from: it keeps its own memory alive and needs no reference to the tensor.
    return tensor->numpy_array_;
  }

  // The shape and the byte size both come from shared memory. Never map a
  // writeable view past the end of the tensor's data.
  const py::dtype& dtype = CachedNumpyDtype(tensor->dtype_);
  uint64_t view_byte_size = dtype.itemsize();
  for (int64_t dim : tensor->dims_) {
    if (dim < 0 ||
        (dim > 0 &&
         view_byte_size > std::numeric_limits<uint64_t>::max() / dim)) {
      throw PythonBackendException(
          "Tensor '" + tensor->name_ + "' has an invalid shape.");
    }
    view_byte_size *= dim;
  }
  if (view_byte_size > tensor->byte_size_) {
    throw PythonBackendException(
        "Tensor '" + tensor->name_ + "' needs " +
        std::to_string(view_byte_size) + " bytes for its shape but has " +
        std::to_string(tensor->byte_size_) + ".");
  }

  // The capsule owns a reference to the tensor, and the tensor owns the shared
  // memory, so the view never outlives the memory it points to.
  py::capsule owner(new std::shared_ptr<PbTensor>(tensor), [](void* ptr) {
    delete static_cast<std::shared_ptr<PbTensor>*>(ptr);
  });
  return py::array(dtype, tensor->dims_, tensor->memory_ptr_, owner);
}
#endif  // TRITON_PB_STUB

void
PbTensor::SaveToSharedMemory(
    std::unique_ptr<SharedMemoryManager>& shm_pool, bool copy_gpu)
{
  if (!tensor_shm_.data_) {
    uint64_t byte_size;
    if (!pb_memory_) {
      byte_size = InlineMemoryOffset(
                      sizeof(TensorShm) + sizeof(int64_t) * dims_.size() +
                      PbString::ShmStructSize(name_)) +
                  PbMemory::ShmStructSize(memory_type_, byte_size_);

    } else {
      byte_size = sizeof(TensorShm) + sizeof(int64_t) * dims_.size() +
                  PbString::ShmStructSize(name_);
    }
    tensor_shm_ = shm_pool->Construct<char>(byte_size);

    tensor_shm_ptr_ = reinterpret_cast<TensorShm*>(tensor_shm_.data_.get());
    tensor_shm_ptr_->dtype = dtype_;
    tensor_shm_ptr_->dims_count = dims_.size();
    shm_handle_ = tensor_shm_.handle_;

    dims_shm_ptr_ = reinterpret_cast<int64_t*>(
        reinterpret_cast<char*>(tensor_shm_ptr_) + sizeof(TensorShm));

    // Write the dimensions data to shared memory.
    for (size_t i = 0; i < dims_.size(); i++) {
      dims_shm_ptr_[i] = dims_[i];
    }

    std::size_t name_offset =
        sizeof(TensorShm) + sizeof(int64_t) * dims_.size();
    name_shm_ = PbString::Create(
        name_, reinterpret_cast<char*>(tensor_shm_ptr_) + name_offset,
        shm_handle_ + name_offset);
    std::size_t pb_memory_offset =
        InlineMemoryOffset(name_offset + PbString::ShmStructSize(name_));

    if (!pb_memory_) {
      pb_memory_ = PbMemory::Create(
          shm_pool, memory_type_, memory_type_id_, byte_size_,
          reinterpret_cast<char*>(memory_ptr_),
          reinterpret_cast<char*>(tensor_shm_ptr_) + pb_memory_offset,
          shm_handle_ + pb_memory_offset, copy_gpu);
      tensor_shm_ptr_->memory = 0;
    } else {
      tensor_shm_ptr_->memory = pb_memory_->ShmHandle();
    }

    memory_ptr_ = pb_memory_->DataPtr();
  }
}

std::unique_ptr<PbTensor>
PbTensor::LoadFromSharedMemory(
    std::unique_ptr<SharedMemoryManager>& shm_pool,
    bi::managed_external_buffer::handle_t tensor_handle, bool open_cuda_handle)
{
  AllocatedSharedMemory<char> tensor_shm = shm_pool->Load<char>(tensor_handle);
  TensorShm* tensor_shm_ptr =
      reinterpret_cast<TensorShm*>(tensor_shm.data_.get());

  // Validate 'dims_count' against the shared-memory region before using it to
  // compute offsets and read the dims array, to avoid an out-of-bounds read
  // when the value is corrupted. The division avoids overflowing the
  // 'sizeof(int64_t) * dims_count' product. Mirrors the MemoryShm::byte_size
  // boundary check.
  char* region_end = reinterpret_cast<char*>(shm_pool->GetBaseAddress()) +
                     shm_pool->GetCurrentCapacity();
  char* dims_begin = tensor_shm.data_.get() + sizeof(TensorShm);
  if (dims_begin > region_end ||
      tensor_shm_ptr->dims_count >
          static_cast<size_t>(region_end - dims_begin) / sizeof(int64_t)) {
    throw PythonBackendException(
        "Attempted to load a tensor with an out-of-bounds 'dims_count'");
  }

  size_t name_offset =
      sizeof(TensorShm) + sizeof(int64_t) * tensor_shm_ptr->dims_count;
  std::unique_ptr<PbString> name_shm = PbString::LoadFromSharedMemory(
      tensor_handle + name_offset, tensor_shm.data_.get() + name_offset);

  std::unique_ptr<PbMemory> pb_memory;
  if (tensor_shm_ptr->memory == 0) {
    std::size_t pb_memory_offset =
        InlineMemoryOffset(name_offset + name_shm->Size());
    pb_memory = PbMemory::LoadFromSharedMemory(
        shm_pool, pb_memory_offset, tensor_shm.data_.get() + pb_memory_offset,
        open_cuda_handle);
  } else {
    pb_memory = PbMemory::LoadFromSharedMemory(
        shm_pool, tensor_shm_ptr->memory, open_cuda_handle);
  }

  return std::unique_ptr<PbTensor>(
      new PbTensor(tensor_shm, name_shm, pb_memory));
}

TRITONSERVER_DataType
PbTensor::TritonDtype() const
{
  return dtype_;
}

void*
PbTensor::DataPtr()
{
  return memory_ptr_;
}

bi::managed_external_buffer::handle_t
PbTensor::ShmHandle()
{
  return shm_handle_;
}

PbTensor::PbTensor(
    AllocatedSharedMemory<char>& tensor_shm,
    std::unique_ptr<PbString>& name_shm, std::unique_ptr<PbMemory>& pb_memory)
    : tensor_shm_(std::move(tensor_shm)), name_shm_(std::move(name_shm)),
      pb_memory_(std::move(pb_memory))
{
  tensor_shm_ptr_ = reinterpret_cast<TensorShm*>(tensor_shm_.data_.get());
  dims_shm_ptr_ = reinterpret_cast<int64_t*>(
      reinterpret_cast<char*>(tensor_shm_ptr_) + sizeof(TensorShm));

  name_ = name_shm_->String();
  dims_ = std::vector<int64_t>(
      dims_shm_ptr_, dims_shm_ptr_ + tensor_shm_ptr_->dims_count);
  dtype_ = tensor_shm_ptr_->dtype;
  dl_managed_tensor_ = nullptr;
  byte_size_ = pb_memory_->ByteSize();
  memory_ptr_ = pb_memory_->DataPtr();
  memory_type_ = pb_memory_->MemoryType();
  memory_type_id_ = pb_memory_->MemoryTypeId();
  shm_handle_ = tensor_shm_.handle_;

#ifdef TRITON_PB_STUB
  if (memory_type_ == TRITONSERVER_MEMORY_CPU ||
      memory_type_ == TRITONSERVER_MEMORY_CPU_PINNED) {
    if (dtype_ == TRITONSERVER_TYPE_BF16) {
      // No native numpy representation for BF16. DLPack should be used instead.
      numpy_array_ = py::none();
    } else if (dtype_ != TRITONSERVER_TYPE_BYTES) {
      // as_numpy() returns a view of the shared memory (AsNumpy).
      numpy_view_ = true;
    } else {
      py::object numpy_array = deserialize_bytes_tensor_cpp(
          static_cast<const uint8_t*>(memory_ptr_), byte_size_);
      numpy_array_ = numpy_array.attr("reshape")(dims_);
    }
  } else {
    numpy_array_ = py::none();
  }
#endif
}
}}}  // namespace triton::backend::python
