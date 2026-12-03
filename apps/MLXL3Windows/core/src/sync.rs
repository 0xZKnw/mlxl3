//! Mutexes that outlive a panic.
//!
//! A thread that panics while holding a `std::sync::Mutex` poisons it, and `lock().unwrap()`
//! then panics in every later caller: one bad command used to break every app command that
//! touches the same state until the app was restarted. The app's shared state (model
//! library, loaded engine, routes, flags, maps) has no invariant spanning several fields that a
//! half-done update could break worse than a permanent failure, so a poisoned lock is taken over
//! with the value as the panicking thread left it.
use std::sync::{Mutex, MutexGuard, PoisonError};

pub trait LockExt<T> {
    /// The guard, also when an earlier holder panicked.
    fn locked(&self) -> MutexGuard<'_, T>;
}

impl<T> LockExt<T> for Mutex<T> {
    fn locked(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::LockExt;
    use std::sync::{Arc, Mutex};

    #[test]
    fn a_poisoned_mutex_stays_usable() {
        let shared = Arc::new(Mutex::new(vec![1]));
        let writer = Arc::clone(&shared);
        let panicked = std::thread::spawn(move || {
            let mut guard = writer.lock().unwrap();
            guard.push(2);
            panic!("command failed while holding the lock");
        })
        .join();
        assert!(panicked.is_err());
        assert!(shared.is_poisoned());
        // `lock().unwrap()` would panic here for every later caller.
        assert!(std::panic::catch_unwind(|| drop(shared.lock().unwrap())).is_err());
        assert_eq!(*shared.locked(), vec![1, 2]);
        shared.locked().push(3);
        assert_eq!(*shared.locked(), vec![1, 2, 3]);
    }

    #[test]
    fn an_unpoisoned_mutex_behaves_like_lock() {
        let shared = Mutex::new(0);
        *shared.locked() += 1;
        assert_eq!(*shared.lock().unwrap(), 1);
    }
}
