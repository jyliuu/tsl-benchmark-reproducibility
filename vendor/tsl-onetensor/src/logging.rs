// Root of logging module. Split into submodules under `src/logging/`.

mod buffers;
mod context;
mod evo;
mod manager;
mod simple;
#[cfg(feature = "evo-logging")]
mod sqlite_logger;
mod summary;
pub mod types;

// Public re-exports to preserve crate::logging::* API
pub use buffers::{
    log_combined_grid, log_component_state, log_epoch_scaling, log_grid_error_combined, log_grid_error_fitted,
    log_split_event,
};
pub use context::{current_epoch, current_tree_id, with_epoch, with_tree_id};
pub use evo::{create_logger, EvoLogger, NoopLogger};
pub use manager::{
    clear_event_sender, drain_logging_events, set_event_sender, try_send_event, with_logger,
};
pub use simple::init_logging;
#[cfg(feature = "evo-logging")]
pub use sqlite_logger::SqliteBufferedLogger;
pub use types::{
    Action, CombinedGridSnapshot, ComponentStateSnapshot, EpochScalingSnapshot, GridError, GridErrorVariant,
    LoggingConfig, LoggingMessage, SplitEvent, Update,
};
