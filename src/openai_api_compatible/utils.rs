use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;



pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn send_sync<T>(tx: &mpsc::Sender<T>, msg: T) -> bool {
    if tokio::runtime::Handle::try_current().is_err() {
        tx.blocking_send(msg).is_ok()
    } else {
        tx.try_send(msg).is_ok()
    }
}