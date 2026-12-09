from hip import hip

def hip_check(call_result):
    err = call_result[0]
    result = call_result[1:]
    if len(result) == 1:
        result = result[0]
    if isinstance(err, hip.hipError_t) and err != hip.hipError_t.hipSuccess:
        raise RuntimeError(str(err))
    return result

# hip-python changed the hipGetDeviceProperties signature at ROCm 10.x:
#   < 10.x : hipGetDeviceProperties(props, device) -- fills `props` in place
#   >= 10.x: hipGetDeviceProperties(device)        -- returns (err, props)
# Stay compatible with both by trying the new form first and falling back
# to the legacy out-parameter form on the resulting TypeError.
try:
    props = hip_check(hip.hipGetDeviceProperties(0))
except TypeError:
    props = hip.hipDeviceProp_t()
    hip_check(hip.hipGetDeviceProperties(props,0))

for attrib in sorted(props.PROPERTIES()):
    print(f"props.{attrib}={getattr(props,attrib)}")
print("ok")
