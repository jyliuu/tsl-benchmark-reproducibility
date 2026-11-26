use crate::logging::types::{
    CombinedGridSnapshot, ComponentStateSnapshot, EpochScalingSnapshot, GridErrorVariant,
    LoggingMessage, SplitEvent,
};

use super::context::{current_epoch, current_tree_id};
use super::manager::{try_send_event, with_logger_mut};

pub fn log_split_event(event: SplitEvent) {
    let epoch = current_epoch().unwrap_or(0);
    let tree_id = current_tree_id().unwrap_or(0);
    // Try global sender first for Rayon threads. If not set, fallback to thread-local logger.
    if !try_send_event(LoggingMessage::Split {
        epoch,
        tree_id,
        event: event.clone(),
    }) {
        let _ = with_logger_mut(|logger| logger.push_split_event(epoch, tree_id, event));
    }
}

pub fn log_combined_grid(snapshot: CombinedGridSnapshot) {
    let _ = with_logger_mut(|logger| logger.push_combined_grid(snapshot));
}

pub fn log_epoch_scaling(snapshot: EpochScalingSnapshot) {
    let _ = with_logger_mut(|logger| logger.push_epoch_scaling(snapshot));
}

pub fn log_component_state(snapshot: ComponentStateSnapshot) {
    let epoch = current_epoch().unwrap_or(0);
    let tree_id = current_tree_id().unwrap_or(0);
    // Try global sender first for Rayon threads. If not set, fallback to thread-local logger.
    if !try_send_event(LoggingMessage::Component {
        epoch,
        tree_id,
        snapshot: snapshot.clone(),
    }) {
        let _ = with_logger_mut(|logger| logger.push_component_state(epoch, tree_id, snapshot));
    }
}

pub fn log_grid_error_combined(err: f64, variant: GridErrorVariant) {
    let epoch = current_epoch().unwrap_or(0);
    // Try global sender first for Rayon threads. If not set, fallback to thread-local logger.
    if !try_send_event(LoggingMessage::GridErrCombined {
        epoch,
        err,
        variant,
    }) {
        let _ = with_logger_mut(|logger| logger.push_grid_error_combined(epoch, err, variant));
    }
}

pub fn log_grid_error_fitted(err: f64, variant: GridErrorVariant) {
    let epoch = current_epoch().unwrap_or(0);
    let tree_id = current_tree_id().unwrap_or(0);
    // Try global sender first for Rayon threads. If not set, fallback to thread-local logger.
    if !try_send_event(LoggingMessage::GridErrFitted {
        epoch,
        tree_id,
        err,
        variant,
    }) {
        let _ =
            with_logger_mut(|logger| logger.push_grid_error_fitted(epoch, tree_id, err, variant));
    }
}
