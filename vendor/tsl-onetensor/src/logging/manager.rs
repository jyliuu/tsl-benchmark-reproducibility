use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Mutex;

use crate::logging::evo::EvoLogger;
use crate::logging::types::LoggingMessage;

use once_cell::sync::Lazy;

thread_local!(static LOGGER: RefCell<Option<Rc<RefCell<Box<dyn EvoLogger>>>>> = const { RefCell::new(None) });

/// Set a logger for the current thread during the execution of `f`, then unset it.
pub fn with_logger<R>(logger: Rc<RefCell<Box<dyn EvoLogger>>>, f: impl FnOnce() -> R) -> R {
    LOGGER.with(|cell| {
        *cell.borrow_mut() = Some(logger);
        let result = f();
        *cell.borrow_mut() = None;
        result
    })
}

/// Execute `f` with a mutable reference to the currently installed thread-local logger, if any.
/// Returns `None` if no logger is installed.
pub(crate) fn with_logger_mut<R>(f: impl FnOnce(&mut dyn EvoLogger) -> R) -> Option<R> {
    LOGGER.with(|cell| {
        if let Some(rc) = &*cell.borrow() {
            let mut borrow = rc.borrow_mut();
            Some(f(borrow.as_mut()))
        } else {
            None
        }
    })
}

// Global unified event sender to allow logging from Rayon worker threads.
// The receiver lives on the training thread and drains events before flush.
// Use an unbounded channel to avoid dropping events under load.
static EVENT_SENDER: Lazy<Mutex<Option<std::sync::mpsc::Sender<LoggingMessage>>>> =
    Lazy::new(|| Mutex::new(None));

pub fn set_event_sender(sender: std::sync::mpsc::Sender<LoggingMessage>) {
    let mut guard = EVENT_SENDER.lock().expect("lock poisoned");
    *guard = Some(sender);
}

pub fn clear_event_sender() {
    let mut guard = EVENT_SENDER.lock().expect("lock poisoned");
    *guard = None;
}

pub fn try_send_event(event: LoggingMessage) -> bool {
    let guard = EVENT_SENDER.lock().expect("lock poisoned");
    if let Some(sender) = &*guard {
        // Unbounded channel: send never blocks; returns false only if receiver is dropped
        sender.send(event).is_ok()
    } else {
        false
    }
}

pub fn drain_logging_events(
    rx: &std::sync::mpsc::Receiver<LoggingMessage>,
    logger_rc: &std::rc::Rc<std::cell::RefCell<Box<dyn crate::logging::EvoLogger>>>,
    epoch: usize,
) {
    while let Ok(msg) = rx.try_recv() {
        match msg {
            LoggingMessage::Split {
                epoch: _,
                tree_id,
                event,
            } => {
                logger_rc
                    .borrow_mut()
                    .push_split_event(epoch, tree_id, event);
            }
            LoggingMessage::Component {
                epoch: _,
                tree_id,
                snapshot,
            } => {
                logger_rc
                    .borrow_mut()
                    .push_component_state(epoch, tree_id, snapshot);
            }
            LoggingMessage::GridErrCombined {
                epoch: _,
                err,
                variant,
            } => {
                logger_rc
                    .borrow_mut()
                    .push_grid_error_combined(epoch, err, variant);
            }
            LoggingMessage::GridErrFitted {
                epoch: _,
                tree_id,
                err,
                variant,
            } => {
                logger_rc
                    .borrow_mut()
                    .push_grid_error_fitted(epoch, tree_id, err, variant);
            }
        }
    }
}
