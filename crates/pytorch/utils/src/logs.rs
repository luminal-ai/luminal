//! Rust `tracing` events, forwarded to Python `logging`.
//!
//! [`ForwardEvents`] is a `tracing_subscriber` layer that hands every
//! event to a [`LogSink`]. With the `python` feature, [`install`] sets it
//! over [`PythonLogging`] as the process's global default, so the search
//! progress core reports on `luminal::search` lands on the Python logger
//! `luminal.search`, where torch's `TORCH_LOGS` switches it like any
//! other logger.
//!
//! An event becomes one record:
//!
//! - **logger**: the event's target with `::` replaced by `.`
//!   ([`logger_name`]);
//! - **level**: ERROR, WARNING, INFO, or DEBUG for both DEBUG and TRACE
//!   ([`python_level`]);
//! - **message**: the `message` field, then every other field as
//!   `key=value` ([`format_message`]).
//!
//! Spans are never recorded: their callsites get [`Interest::never`], so
//! the `#[tracing::instrument]` spans in core's hot code stay disabled,
//! at the cost of one cached check, whatever subscriber is installed.

use std::fmt::{Debug, Write as _};

use tracing::field::{Field, Visit};
use tracing::subscriber::Interest;
use tracing::{Event, Level, Metadata, Subscriber};
use tracing_subscriber::layer::{Context, Layer};

/// Python `logging.DEBUG`.
pub const DEBUG: i32 = 10;
/// Python `logging.INFO`.
pub const INFO: i32 = 20;
/// Python `logging.WARNING`.
pub const WARNING: i32 = 30;
/// Python `logging.ERROR`.
pub const ERROR: i32 = 40;

/// The Python level a `tracing` level is logged at. Python has no level
/// below DEBUG, so TRACE is logged as DEBUG.
pub fn python_level(level: &Level) -> i32 {
    match *level {
        Level::ERROR => ERROR,
        Level::WARN => WARNING,
        Level::INFO => INFO,
        Level::DEBUG | Level::TRACE => DEBUG,
    }
}

/// The Python logger a `tracing` target is logged on: `luminal::search`
/// is `luminal.search`, so a Rust crate's targets land under the logger
/// named after the crate.
pub fn logger_name(target: &str) -> String {
    target.replace("::", ".")
}

/// An event's text: its `message` field, then every other field as
/// `key=value`, separated by spaces. Values are written with `Debug`, as
/// `tracing_subscriber`'s own formatter writes them, so a string field
/// is quoted and the message is not.
pub fn format_message(event: &Event<'_>) -> String {
    let mut fields = Fields::default();
    event.record(&mut fields);
    match (fields.message.is_empty(), fields.rest.is_empty()) {
        (_, true) => fields.message,
        (true, false) => fields.rest,
        (false, false) => format!("{} {}", fields.message, fields.rest),
    }
}

#[derive(Default)]
struct Fields {
    message: String,
    rest: String,
}

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            self.record_debug(field, &value);
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "message" {
            let _ = write!(self.message, "{value:?}");
        } else {
            if !self.rest.is_empty() {
                self.rest.push(' ');
            }
            let _ = write!(self.rest, "{}={value:?}", field.name());
        }
    }
}

/// Where [`ForwardEvents`] delivers events.
pub trait LogSink: Send + Sync + 'static {
    /// Deliver one event. `message` formats its text: call it only once
    /// the destination is known to take the record, so that an event
    /// nobody shows is never formatted.
    fn forward(&self, metadata: &'static Metadata<'static>, message: impl FnOnce() -> String);
}

/// A `tracing_subscriber` layer that forwards events, and only events,
/// to a [`LogSink`]. Span callsites get [`Interest::never`].
pub struct ForwardEvents<S> {
    sink: S,
}

impl<S> ForwardEvents<S> {
    pub fn new(sink: S) -> Self {
        Self { sink }
    }
}

impl<S: LogSink, C: Subscriber> Layer<C> for ForwardEvents<S> {
    fn register_callsite(&self, metadata: &'static Metadata<'static>) -> Interest {
        if metadata.is_span() {
            Interest::never()
        } else {
            Interest::always()
        }
    }

    fn enabled(&self, metadata: &Metadata<'_>, _: Context<'_, C>) -> bool {
        !metadata.is_span()
    }

    fn on_event(&self, event: &Event<'_>, _: Context<'_, C>) {
        self.sink
            .forward(event.metadata(), || format_message(event));
    }
}

#[cfg(feature = "python")]
pub use python::{PythonLogging, install};

#[cfg(feature = "python")]
mod python {
    use std::ffi::c_int;

    use pyo3::prelude::*;
    use pyo3::types::PyTuple;
    use tracing::Metadata;
    use tracing_subscriber::layer::SubscriberExt;

    use super::{ForwardEvents, LogSink, logger_name, python_level};

    unsafe extern "C" {
        // Not declared by `pyo3::ffi` under `abi3` (it is outside the
        // limited API), but exported by every CPython since 3.4, and
        // resolved from the interpreter when the extension loads.
        fn PyGILState_Check() -> c_int;
    }

    /// Python `logging`, as a [`LogSink`].
    ///
    /// THE THREADING RULE: an event is forwarded only from a thread that
    /// already holds the GIL, and is dropped on any other thread. This
    /// sink never waits for the GIL. A worker thread that blocked on it
    /// while the thread holding the GIL waited for that worker (a scoped
    /// pool, a join) would deadlock both. The compiler extensions keep
    /// the GIL for the whole of `search` and report progress from the
    /// thread that called it, so search progress is delivered; an event
    /// from a worker thread, or from inside a `Python::detach`, is not.
    ///
    /// For each event the sink asks the logger `isEnabledFor` first, and
    /// formats the event only if it is. The record carries the Rust
    /// source file and line the event came from. A Python exception
    /// raised while logging is discarded: logging never fails a compile.
    pub struct PythonLogging;

    impl LogSink for PythonLogging {
        fn forward(&self, metadata: &'static Metadata<'static>, message: impl FnOnce() -> String) {
            // SAFETY: always safe to call; it reads this thread's state.
            if unsafe { PyGILState_Check() } != 1 {
                return;
            }
            // Holding the GIL, this attaches without waiting. It returns
            // `None`, rather than panicking, while the interpreter
            // finalizes.
            let _ = Python::try_attach(|py| log(py, metadata, message));
        }
    }

    fn log(
        py: Python<'_>,
        metadata: &'static Metadata<'static>,
        message: impl FnOnce() -> String,
    ) -> PyResult<()> {
        let name = logger_name(metadata.target());
        let level = python_level(metadata.level());
        let logger = py
            .import("logging")?
            .getattr("getLogger")?
            .call1((name.as_str(),))?;
        if !logger.call_method1("isEnabledFor", (level,))?.is_truthy()? {
            return Ok(());
        }
        // What `Logger.log` does, except that the record is placed at the
        // Rust source of the event rather than at the Python frame that
        // called into the extension. No arguments, so a `%` in the
        // message is never interpolated.
        let record = logger.call_method1(
            "makeRecord",
            (
                name.as_str(),
                level,
                source_path(metadata.file()),
                metadata.line().unwrap_or(0),
                message(),
                PyTuple::empty(py),
                py.None(),
            ),
        )?;
        logger.call_method1("handle", (record,))?;
        Ok(())
    }

    /// The source file an event came from, as a path that names it from
    /// anywhere. Cargo compiles a workspace member from the workspace
    /// root and names its files relative to it (`src/search_support.rs`),
    /// while a log formatter reads a relative path against the working
    /// directory (torch's resolves it), which names some other file. A
    /// relative path is therefore anchored at the workspace root the
    /// extension was built in: three levels above this crate, where its
    /// manifest finds the core crate (`../../..`). Paths cargo already
    /// gave absolute, such as a registry crate's, are kept.
    fn source_path(file: Option<&str>) -> String {
        let Some(file) = file else {
            return "<rust>".to_string();
        };
        let path = std::path::Path::new(file);
        if path.is_absolute() {
            return file.to_string();
        }
        match std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
        {
            Some(root) => root.join(path).to_string_lossy().into_owned(),
            None => file.to_string(),
        }
    }

    /// Set [`ForwardEvents`] over [`PythonLogging`] as this process's
    /// global `tracing` subscriber. Returns whether it was set: if another
    /// global default is already set, that one is left in place.
    ///
    /// Each extension module links its own copy of `tracing`, with its own
    /// global default, so each compiler extension calls this from its
    /// module init.
    pub fn install() -> bool {
        let subscriber = tracing_subscriber::registry().with(ForwardEvents::new(PythonLogging));
        tracing::subscriber::set_global_default(subscriber).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use tracing::Metadata;
    use tracing_subscriber::layer::SubscriberExt;

    use super::*;

    /// Records `(logger, level, message)` for each event on a logger it
    /// takes, and formats nothing for the others.
    #[derive(Clone, Default)]
    struct Recorder {
        records: Arc<Mutex<Vec<(String, i32, String)>>>,
        declined: Arc<AtomicUsize>,
    }

    impl LogSink for Recorder {
        fn forward(&self, metadata: &'static Metadata<'static>, message: impl FnOnce() -> String) {
            let logger = logger_name(metadata.target());
            if logger.starts_with("quiet") {
                self.declined.fetch_add(1, Ordering::Relaxed);
                return;
            }
            let level = python_level(metadata.level());
            self.records
                .lock()
                .unwrap()
                .push((logger, level, message()));
        }
    }

    fn with_recorder(body: impl FnOnce()) -> Recorder {
        let recorder = Recorder::default();
        let subscriber = tracing_subscriber::registry().with(ForwardEvents::new(recorder.clone()));
        tracing::subscriber::with_default(subscriber, body);
        recorder
    }

    #[test]
    fn levels_map_to_pythons() {
        assert_eq!(python_level(&Level::ERROR), 40);
        assert_eq!(python_level(&Level::WARN), 30);
        assert_eq!(python_level(&Level::INFO), 20);
        assert_eq!(python_level(&Level::DEBUG), 10);
        assert_eq!(python_level(&Level::TRACE), 10);
    }

    #[test]
    fn targets_name_loggers() {
        assert_eq!(logger_name("luminal::search"), "luminal.search");
        assert_eq!(logger_name("luminal"), "luminal");
        assert_eq!(
            logger_name("luminal_pytorch_utils::pt2_parser"),
            "luminal_pytorch_utils.pt2_parser"
        );
    }

    #[test]
    fn events_are_forwarded_with_their_logger_level_and_message() {
        let recorder = with_recorder(|| {
            tracing::error!(target: "luminal::search", "broke");
            tracing::warn!(target: "luminal::search", "careful");
            tracing::info!(target: "luminal::search", "baseline {} ms", 4);
            tracing::debug!(target: "luminal", candidate = 2, "slower");
            tracing::trace!(target: "luminal_cuda_lite::search", name = "x", ok = true);
            tracing::info!(target: "luminal::search", "100% of {}", "it");
        });
        let records = recorder.records.lock().unwrap().clone();
        let expected = [
            ("luminal.search", ERROR, "broke"),
            ("luminal.search", WARNING, "careful"),
            ("luminal.search", INFO, "baseline 4 ms"),
            ("luminal", DEBUG, "slower candidate=2"),
            ("luminal_cuda_lite.search", DEBUG, "name=\"x\" ok=true"),
            ("luminal.search", INFO, "100% of it"),
        ];
        assert_eq!(records.len(), expected.len(), "{records:?}");
        for (record, (logger, level, message)) in records.iter().zip(expected) {
            assert_eq!(
                (record.0.as_str(), record.1, record.2.as_str()),
                (logger, level, message)
            );
        }
    }

    #[test]
    fn an_event_the_sink_declines_is_never_formatted() {
        /// Counts how often it is formatted.
        struct Counted(Arc<AtomicUsize>);
        impl Debug for Counted {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fetch_add(1, Ordering::Relaxed);
                f.write_str("counted")
            }
        }
        let formatted = Arc::new(AtomicUsize::new(0));
        let recorder = with_recorder(|| {
            let value = Counted(formatted.clone());
            tracing::info!(target: "quiet::search", value = ?value, "skipped");
        });
        assert_eq!(recorder.declined.load(Ordering::Relaxed), 1);
        assert_eq!(formatted.load(Ordering::Relaxed), 0);
        assert!(recorder.records.lock().unwrap().is_empty());
    }

    #[test]
    fn spans_are_never_enabled() {
        let recorder = with_recorder(|| {
            let span = tracing::info_span!(target: "luminal::search", "hot");
            assert!(span.is_disabled());
            let _entered = span.enter();
            tracing::info!(target: "luminal::search", "inside");
        });
        let records = recorder.records.lock().unwrap().clone();
        assert_eq!(
            records,
            [("luminal.search".to_string(), INFO, "inside".to_string())]
        );
    }
}
