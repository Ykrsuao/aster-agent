// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin PyO3 bindings over `mxc-sdk` v1 for Aster's OS-native sandbox backend.

use std::io::{Read, Write};
use std::sync::Mutex;

use mxc_sdk::v1::{
    self, ContainerRequest, Containment, FilesystemPolicy, MxcProcess as SdkProcess, NetworkAction,
    NetworkEgressPolicy, NetworkIngressPolicy, NetworkPolicy, SpawnOptions, StreamCloser,
    WaitResult,
};
#[cfg(windows)]
use mxc_sdk::v1::{ClipboardPolicy, UiPolicy};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

#[cfg(windows)]
mod win_limits {
    use std::mem::size_of;
    use windows::Win32::Foundation::{CloseHandle, FILETIME, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectBasicAccountingInformation,
        JobObjectExtendedLimitInformation, QueryInformationJobObject, SetInformationJobObject,
        TerminateJobObject, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_JOB_MEMORY,
        JOB_OBJECT_LIMIT_JOB_TIME, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOB_OBJECT_LIMIT_PROCESS_TIME,
    };
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, TerminateProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_SET_QUOTA, PROCESS_TERMINATE,
    };

    pub struct LimitJob {
        handle: HANDLE,
    }

    // SAFETY: Windows Job Object HANDLEs are kernel handles safe to send across threads
    // when access is synchronized by a Mutex.
    unsafe impl Send for LimitJob {}

    impl LimitJob {
        pub fn attach(
            pid: u32,
            memory_limit_bytes: Option<usize>,
            cpu_limit_seconds: Option<f64>,
        ) -> Result<Self, String> {
            unsafe {
                let job = CreateJobObjectW(None, None)
                    .map_err(|e| format!("CreateJobObjectW failed: {e}"))?;
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                let mut flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                if let Some(mem) = memory_limit_bytes {
                    flags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
                    info.JobMemoryLimit = mem;
                }
                if let Some(cpu_s) = cpu_limit_seconds {
                    flags |= JOB_OBJECT_LIMIT_JOB_TIME | JOB_OBJECT_LIMIT_PROCESS_TIME;
                    // Windows Job time limits are in 100-nanosecond ticks.
                    let base_user_s = query_process_usage(pid)
                        .map(|u| u.user_cpu_seconds)
                        .unwrap_or(0.0);
                    let job_ticks = (cpu_s.max(0.001) * 10_000_000.0).ceil() as i64;
                    let proc_ticks =
                        ((base_user_s + cpu_s.max(0.001)) * 10_000_000.0).ceil() as i64;
                    info.BasicLimitInformation.PerJobUserTimeLimit = job_ticks;
                    info.BasicLimitInformation.PerProcessUserTimeLimit = proc_ticks;
                }
                info.BasicLimitInformation.LimitFlags = flags;
                if let Err(e) = SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const _,
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                ) {
                    let _ = CloseHandle(job);
                    return Err(format!("SetInformationJobObject failed: {e}"));
                }
                let hproc = match OpenProcess(
                    PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION,
                    false,
                    pid,
                ) {
                    Ok(h) => h,
                    Err(e) => {
                        let _ = CloseHandle(job);
                        return Err(format!("OpenProcess({pid}) failed: {e}"));
                    }
                };
                let assign = AssignProcessToJobObject(job, hproc);
                let _ = CloseHandle(hproc);
                if let Err(e) = assign {
                    let _ = CloseHandle(job);
                    return Err(format!("AssignProcessToJobObject({pid}) failed: {e}"));
                }
                Ok(Self { handle: job })
            }
        }

        pub fn query_accounting(&self) -> Option<(u64, f64)> {
            unsafe {
                let mut acct = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION::default();
                let mut ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                let ok_acct = QueryInformationJobObject(
                    Some(self.handle),
                    JobObjectBasicAccountingInformation,
                    &mut acct as *mut _ as *mut _,
                    size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() as u32,
                    None,
                )
                .is_ok();
                let ok_ext = QueryInformationJobObject(
                    Some(self.handle),
                    JobObjectExtendedLimitInformation,
                    &mut ext as *mut _ as *mut _,
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    None,
                )
                .is_ok();
                if !ok_acct && !ok_ext {
                    return None;
                }
                let peak_mem = if ok_ext {
                    ext.PeakJobMemoryUsed as u64
                } else {
                    0
                };
                let user_secs = if ok_acct {
                    (acct.TotalUserTime.max(0) as f64) / 10_000_000.0
                } else {
                    0.0
                };
                Some((peak_mem, user_secs))
            }
        }

        pub fn terminate(&self) {
            unsafe {
                let _ = TerminateJobObject(self.handle, 1);
            }
        }
    }

    impl Drop for LimitJob {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }

    fn filetime_to_secs(ft: FILETIME) -> f64 {
        let ticks = ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64);
        (ticks as f64) / 10_000_000.0
    }

    pub struct ProcessUsage {
        pub working_set_bytes: u64,
        pub commit_bytes: u64,
        pub peak_commit_bytes: u64,
        pub user_cpu_seconds: f64,
        pub total_cpu_seconds: f64,
    }

    pub fn terminate_pid(pid: u32) {
        if pid == 0 {
            return;
        }
        unsafe {
            if let Ok(hproc) = OpenProcess(PROCESS_TERMINATE, false, pid) {
                let _ = TerminateProcess(hproc, 1);
                let _ = CloseHandle(hproc);
            }
        }
    }

    pub fn query_process_usage(pid: u32) -> Option<ProcessUsage> {
        unsafe {
            let hproc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut mem = PROCESS_MEMORY_COUNTERS {
                cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                ..Default::default()
            };
            let ok_mem = GetProcessMemoryInfo(hproc, &mut mem, mem.cb).is_ok();
            let mut creation = FILETIME::default();
            let mut exit = FILETIME::default();
            let mut kernel = FILETIME::default();
            let mut user = FILETIME::default();
            let ok_time =
                GetProcessTimes(hproc, &mut creation, &mut exit, &mut kernel, &mut user).is_ok();
            let _ = CloseHandle(hproc);
            if !ok_mem && !ok_time {
                return None;
            }
            let user_s = if ok_time { filetime_to_secs(user) } else { 0.0 };
            let kernel_s = if ok_time {
                filetime_to_secs(kernel)
            } else {
                0.0
            };
            Some(ProcessUsage {
                working_set_bytes: if ok_mem { mem.WorkingSetSize as u64 } else { 0 },
                commit_bytes: if ok_mem { mem.PagefileUsage as u64 } else { 0 },
                peak_commit_bytes: if ok_mem {
                    mem.PeakPagefileUsage as u64
                } else {
                    0
                },
                user_cpu_seconds: user_s,
                total_cpu_seconds: user_s + kernel_s,
            })
        }
    }
}

fn map_sdk_error(err: v1::Error) -> PyErr {
    let mut msg = format!("{}: {}", err.code, err.message);
    if let Some(remediation) = err.remediation {
        msg.push_str(&format!(" ({remediation})"));
    }
    PyRuntimeError::new_err(msg)
}

#[pyfunction]
fn platform_support(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = py.detach(v1::platform_support);
    let dict = PyDict::new(py);
    dict.set_item("is_supported", info.is_supported)?;
    dict.set_item("available_methods", info.available_methods)?;
    dict.set_item("reason", info.reason)?;
    Ok(dict.unbind())
}

#[pyfunction]
fn available_backends(py: Python<'_>) -> PyResult<Py<PyList>> {
    let backends = py.detach(v1::available_backends);
    let list = PyList::empty(py);
    for backend in backends {
        let item = PyDict::new(py);
        item.set_item("backend", backend.backend)?;
        item.set_item("tier", backend.tier)?;
        let caps: Vec<String> = backend
            .capabilities
            .iter()
            .map(|c| format!("{c:?}"))
            .collect();
        item.set_item("capabilities", caps)?;
        item.set_item("warnings", backend.warnings)?;
        list.append(item)?;
    }
    Ok(list.unbind())
}

#[pyfunction]
fn probe_process_container(py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
    #[cfg(windows)]
    {
        let out = py.detach(|| v1::probe(None)).map_err(map_sdk_error)?;
        let dict = PyDict::new(py);
        dict.set_item("tier", out.tier)?;
        dict.set_item("error", out.error)?;
        dict.set_item("warnings", out.warnings)?;
        dict.set_item(
            "supports_deny_paths",
            out.probes.base_container_supports_deny_paths,
        )?;
        Ok(Some(dict.unbind()))
    }
    #[cfg(not(windows))]
    {
        let _ = py;
        Ok(None)
    }
}

fn read_stream<'py>(
    py: Python<'py>,
    slot: &Mutex<Option<Box<dyn Read + Send>>>,
    label: &str,
    max_bytes: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if max_bytes == 0 {
        return Err(PyValueError::new_err("max_bytes must be positive"));
    }
    let data = py.detach(|| -> PyResult<Vec<u8>> {
        let mut guard = slot
            .lock()
            .map_err(|_| PyRuntimeError::new_err(format!("{label} lock poisoned")))?;
        let Some(reader) = guard.as_mut() else {
            return Ok(Vec::new());
        };
        let mut buf = vec![0u8; max_bytes];
        match reader.read(&mut buf) {
            Ok(0) => {
                guard.take();
                Ok(Vec::new())
            }
            Ok(n) => {
                buf.truncate(n);
                Ok(buf)
            }
            Err(e) => Err(PyOSError::new_err(format!(
                "sandbox {label} read failed: {e}"
            ))),
        }
    })?;
    Ok(PyBytes::new(py, &data))
}

#[pyclass(module = "aster_mxc._aster_mxc")]
struct MxcProcess {
    pid: u32,
    warnings: Vec<String>,
    process: Mutex<Option<SdkProcess>>,
    stdin: Mutex<Option<Box<dyn Write + Send>>>,
    stdout: Mutex<Option<Box<dyn Read + Send>>>,
    stderr: Mutex<Option<Box<dyn Read + Send>>>,
    stdout_closer: Mutex<Option<StreamCloser>>,
    stderr_closer: Mutex<Option<StreamCloser>>,
    #[cfg(windows)]
    limit_job: Mutex<Option<win_limits::LimitJob>>,
}

#[pymethods]
impl MxcProcess {
    #[getter]
    fn pid(&self) -> u32 {
        self.pid
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    fn write_stdin(&self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        let buf = data.to_vec();
        py.detach(|| {
            let mut guard = self
                .stdin
                .lock()
                .map_err(|_| PyRuntimeError::new_err("stdin lock poisoned"))?;
            let writer = guard
                .as_mut()
                .ok_or_else(|| PyOSError::new_err("sandbox stdin is closed"))?;
            writer
                .write_all(&buf)
                .and_then(|_| writer.flush())
                .map_err(|e| PyOSError::new_err(format!("sandbox stdin write failed: {e}")))
        })
    }

    fn close_stdin(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            if let Ok(mut guard) = self.stdin.lock() {
                guard.take();
            }
        });
        Ok(())
    }

    #[pyo3(signature = (max_bytes=65536))]
    fn read_stdout<'py>(&self, py: Python<'py>, max_bytes: usize) -> PyResult<Bound<'py, PyBytes>> {
        read_stream(py, &self.stdout, "stdout", max_bytes)
    }

    #[pyo3(signature = (max_bytes=65536))]
    fn read_stderr<'py>(&self, py: Python<'py>, max_bytes: usize) -> PyResult<Bound<'py, PyBytes>> {
        read_stream(py, &self.stderr, "stderr", max_bytes)
    }

    #[pyo3(signature = (memory_limit_bytes=None, cpu_limit_seconds=None, pid=None))]
    fn apply_limits(
        &self,
        py: Python<'_>,
        memory_limit_bytes: Option<usize>,
        cpu_limit_seconds: Option<f64>,
        pid: Option<u32>,
    ) -> PyResult<bool> {
        #[cfg(windows)]
        {
            if memory_limit_bytes.is_none() && cpu_limit_seconds.is_none() {
                return Ok(true);
            }
            let target_pid = pid.unwrap_or(self.pid);
            let job = py
                .detach(|| {
                    win_limits::LimitJob::attach(target_pid, memory_limit_bytes, cpu_limit_seconds)
                })
                .map_err(PyRuntimeError::new_err)?;
            let mut guard = self
                .limit_job
                .lock()
                .map_err(|_| PyRuntimeError::new_err("limit_job lock poisoned"))?;
            *guard = Some(job);
            Ok(true)
        }
        #[cfg(not(windows))]
        {
            let _ = (py, memory_limit_bytes, cpu_limit_seconds, pid);
            Ok(false)
        }
    }

    #[pyo3(signature = (pid=None))]
    fn resource_usage(&self, py: Python<'_>, pid: Option<u32>) -> PyResult<Option<Py<PyDict>>> {
        #[cfg(windows)]
        {
            let target_pid = pid.unwrap_or(self.pid);
            let (proc_usage, job_usage) = py.detach(|| {
                let p = win_limits::query_process_usage(target_pid);
                let j = self
                    .limit_job
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().and_then(|job| job.query_accounting()));
                (p, j)
            });
            if proc_usage.is_none() && job_usage.is_none() {
                return Ok(None);
            }
            let dict = PyDict::new(py);
            if let Some(p) = proc_usage {
                dict.set_item("working_set_bytes", p.working_set_bytes)?;
                dict.set_item("commit_bytes", p.commit_bytes)?;
                dict.set_item("peak_commit_bytes", p.peak_commit_bytes)?;
                dict.set_item("user_cpu_seconds", p.user_cpu_seconds)?;
                dict.set_item("total_cpu_seconds", p.total_cpu_seconds)?;
            }
            if let Some((peak_job_mem, job_user_cpu)) = job_usage {
                dict.set_item("job_peak_memory_bytes", peak_job_mem)?;
                dict.set_item("job_user_cpu_seconds", job_user_cpu)?;
            }
            Ok(Some(dict.unbind()))
        }
        #[cfg(not(windows))]
        {
            let _ = (py, pid);
            Ok(None)
        }
    }

    fn kill(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            // Kill the process before closing stdout/stderr pipes: closing stdout
            // wakes the reader thread, which immediately calls wait() and takes
            // self.process.lock(). Killing first avoids racing with wait().
            #[cfg(windows)]
            if let Ok(job) = self.limit_job.lock() {
                if let Some(j) = job.as_ref() {
                    j.terminate();
                }
            }
            let killed_via_sdk = if let Ok(mut guard) = self.process.try_lock() {
                if let Some(proc) = guard.as_mut() {
                    let _ = proc.kill();
                    true
                } else {
                    true
                }
            } else {
                false
            };
            if !killed_via_sdk && self.pid != 0 {
                // Another thread holds self.process inside wait_detailed(); send
                // an OS-level kill so wait() unblocks and close() cannot deadlock.
                #[cfg(windows)]
                win_limits::terminate_pid(self.pid);
                #[cfg(unix)]
                {
                    // SAFETY: POSIX kill(2) on a live child PID currently being
                    // waited on by wait_detailed() (so the PID cannot be recycled).
                    unsafe extern "C" {
                        fn kill(pid: i32, sig: i32) -> i32;
                    }
                    const SIGKILL: i32 = 9;
                    if let Ok(pid) = i32::try_from(self.pid) {
                        unsafe {
                            kill(pid, SIGKILL);
                        }
                    }
                }
            }
            if let Ok(mut closer) = self.stdout_closer.lock() {
                if let Some(c) = closer.take() {
                    c.close();
                }
            }
            if let Ok(mut closer) = self.stderr_closer.lock() {
                if let Some(c) = closer.take() {
                    c.close();
                }
            }
            if let Ok(mut stdin) = self.stdin.try_lock() {
                stdin.take();
            }
        });
        Ok(())
    }

    fn wait(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let outcome = py.detach(|| -> PyResult<Option<WaitResult>> {
            let mut guard = self
                .process
                .lock()
                .map_err(|_| PyRuntimeError::new_err("process lock poisoned"))?;
            let Some(proc) = guard.as_mut() else {
                return Ok(None);
            };
            proc.wait_detailed().map(Some).map_err(map_sdk_error)
        })?;
        let dict = PyDict::new(py);
        match outcome {
            Some(WaitResult::Exited(code)) => {
                dict.set_item("status", "exited")?;
                dict.set_item("code", code)?;
            }
            Some(WaitResult::TimedOut) => {
                dict.set_item("status", "timed_out")?;
                dict.set_item("code", py.None())?;
            }
            None => {
                dict.set_item("status", "closed")?;
                dict.set_item("code", py.None())?;
            }
        }
        Ok(dict.unbind())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.kill(py)?;
        py.detach(|| {
            if let Ok(mut guard) = self.process.lock() {
                if let Some(mut proc) = guard.take() {
                    let _ = proc.kill();
                    let _ = proc.wait();
                }
            }
            // Use try_lock so a reader/writer thread still unwinding from EOF/EPIPE
            // cannot deadlock close(); Drop frees any remaining handle afterward.
            if let Ok(mut stdin) = self.stdin.try_lock() {
                stdin.take();
            }
            if let Ok(mut stdout) = self.stdout.try_lock() {
                stdout.take();
            }
            if let Ok(mut stderr) = self.stderr.try_lock() {
                stderr.take();
            }
            #[cfg(windows)]
            if let Ok(mut job) = self.limit_job.lock() {
                job.take();
            }
        });
        Ok(())
    }
}

#[pyfunction]
#[pyo3(signature = (
    command,
    *,
    cwd=None,
    env=None,
    inherit_default_env=false,
    readwrite_paths=vec![],
    readonly_paths=vec![],
    denied_paths=vec![],
    network=false,
    timeout_ms=None,
))]
#[allow(clippy::too_many_arguments)]
fn spawn(
    py: Python<'_>,
    command: String,
    cwd: Option<String>,
    env: Option<Vec<(String, String)>>,
    inherit_default_env: bool,
    readwrite_paths: Vec<String>,
    readonly_paths: Vec<String>,
    denied_paths: Vec<String>,
    network: bool,
    timeout_ms: Option<u32>,
) -> PyResult<MxcProcess> {
    let mut req = ContainerRequest::new(command);
    req.containment = Containment::Process;
    req.working_directory = cwd;
    req.environment = env;
    req.inherit_default_environment = Some(inherit_default_env);
    req.timeout_ms = timeout_ms;
    req.filesystem = Some(FilesystemPolicy {
        readwrite_paths,
        readonly_paths,
        denied_paths,
        clear_policy_on_exit: None,
    });
    // Bubblewrap (Linux) and Seatbelt (macOS) reject host_loopback=Allow under
    // ingress.default=Deny; Windows ProcessContainer needs it for localhost traffic.
    let host_loopback = if cfg!(windows) && network {
        NetworkAction::Allow
    } else {
        NetworkAction::Deny
    };
    req.network = Some(NetworkPolicy {
        egress: Some(NetworkEgressPolicy {
            default: Some(if network {
                NetworkAction::Allow
            } else {
                NetworkAction::Deny
            }),
            allow: None,
            deny: None,
        }),
        ingress: Some(NetworkIngressPolicy {
            default: Some(NetworkAction::Deny),
            host_loopback: Some(host_loopback),
        }),
        runtime_config: None,
    });

    #[cfg(windows)]
    {
        // CPython's _ssl and _ctypes link crypt32/ole32/user32 whose DllMain fails under
        // WIN32K_SYSTEM_CALL_DISABLE_ALWAYS_ON; keep clipboard and input injection blocked.
        req.ui = Some(UiPolicy {
            disable: false,
            clipboard: ClipboardPolicy::None,
            allow_input_injection: false,
        });
    }

    let mut proc = py
        .detach(|| v1::spawn(req, SpawnOptions::default()))
        .map_err(map_sdk_error)?;

    let pid = proc.id();
    let warnings = proc.warnings();
    let stdin = proc.take_stdin();
    let stdout = proc.take_stdout();
    let stderr = proc.take_stderr();
    let stdout_closer = proc.stdout_closer();
    let stderr_closer = proc.stderr_closer();

    Ok(MxcProcess {
        pid,
        warnings,
        process: Mutex::new(Some(proc)),
        stdin: Mutex::new(stdin),
        stdout: Mutex::new(stdout),
        stderr: Mutex::new(stderr),
        stdout_closer: Mutex::new(stdout_closer),
        stderr_closer: Mutex::new(stderr_closer),
        #[cfg(windows)]
        limit_job: Mutex::new(None),
    })
}

#[pymodule]
fn _aster_mxc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(platform_support, m)?)?;
    m.add_function(wrap_pyfunction!(available_backends, m)?)?;
    m.add_function(wrap_pyfunction!(probe_process_container, m)?)?;
    m.add_function(wrap_pyfunction!(spawn, m)?)?;
    m.add_class::<MxcProcess>()?;
    Ok(())
}
