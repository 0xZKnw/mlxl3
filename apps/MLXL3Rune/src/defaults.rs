//! The app's preferences (`UserDefaults`), shared with the SwiftUI app: same domain
//! (`io.mlxl3.desktop`), same keys and value types, so either app opens with the other's
//! choices. `MLXL3_PREFERENCES_DOMAIN` points the prototype at another domain.

use std::collections::HashMap;

use objc2::rc::{Allocated, Retained};
use objc2::runtime::AnyObject;
use objc2::{class, msg_send};

use crate::macos::{ns_string, rust_string};

pub const APP_DOMAIN: &str = "io.mlxl3.desktop";

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFGetTypeID(cf: *const std::ffi::c_void) -> usize;
    fn CFBooleanGetTypeID() -> usize;
}

pub struct Defaults {
    obj: Retained<AnyObject>,
    pub domain: String,
}

impl Defaults {
    /// A suite (`initWithSuiteName:`), or the standard defaults when this process is the
    /// bundle that owns the domain (a suite named after the main bundle is refused).
    pub fn open(domain: &str) -> Option<Defaults> {
        // SAFETY: Foundation calls with valid objects; the result is retained.
        unsafe {
            let bundle: *mut AnyObject = msg_send![class!(NSBundle), mainBundle];
            let id: *mut AnyObject = if bundle.is_null() {
                std::ptr::null_mut()
            } else {
                msg_send![bundle, bundleIdentifier]
            };
            let obj: Option<Retained<AnyObject>> = if rust_string(id).as_deref() == Some(domain) {
                msg_send![class!(NSUserDefaults), standardUserDefaults]
            } else {
                let alloc: Allocated<AnyObject> = msg_send![class!(NSUserDefaults), alloc];
                msg_send![alloc, initWithSuiteName: &*ns_string(domain)]
            };
            obj.map(|obj| Defaults {
                obj,
                domain: domain.to_string(),
            })
        }
    }

    /// The app's domain, or `MLXL3_PREFERENCES_DOMAIN`.
    pub fn app() -> Option<Defaults> {
        let domain = std::env::var("MLXL3_PREFERENCES_DOMAIN")
            .ok()
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| APP_DOMAIN.into());
        Defaults::open(&domain)
    }

    fn object(&self, key: &str) -> Option<*mut AnyObject> {
        // SAFETY: `objectForKey:` returns an autoreleased object or nil.
        let o: *mut AnyObject = unsafe { msg_send![&*self.obj, objectForKey: &*ns_string(key)] };
        (!o.is_null()).then_some(o)
    }

    fn is(o: *mut AnyObject, class: &objc2::runtime::AnyClass) -> bool {
        // SAFETY: `o` is a live object.
        unsafe { msg_send![o, isKindOfClass: class] }
    }

    fn is_bool(o: *mut AnyObject) -> bool {
        // SAFETY: Foundation objects are CF types (toll-free bridged).
        unsafe { CFGetTypeID(o.cast()) == CFBooleanGetTypeID() }
    }

    /// `object(forKey:) != nil`.
    pub fn has(&self, key: &str) -> bool {
        self.object(key).is_some()
    }

    pub fn string(&self, key: &str) -> Option<String> {
        let o = self.object(key)?;
        if Self::is(o, class!(NSString)) {
            rust_string(o)
        } else {
            None
        }
    }

    /// A stored boolean only (`as? NSNumber` that is a CFBoolean).
    pub fn bool(&self, key: &str) -> Option<bool> {
        let o = self.object(key)?;
        if !Self::is(o, class!(NSNumber)) || !Self::is_bool(o) {
            return None;
        }
        // SAFETY: an NSNumber.
        Some(unsafe { msg_send![o, boolValue] })
    }

    /// `UserDefaults.bool(forKey:)`: false when absent or not a number.
    pub fn flag(&self, key: &str) -> bool {
        self.object(key)
            .is_some_and(|o| Self::is(o, class!(NSNumber)) && unsafe { msg_send![o, boolValue] })
    }

    /// A stored number that is not a boolean.
    pub fn number(&self, key: &str) -> Option<f64> {
        let o = self.object(key)?;
        if !Self::is(o, class!(NSNumber)) || Self::is_bool(o) {
            return None;
        }
        // SAFETY: an NSNumber.
        Some(unsafe { msg_send![o, doubleValue] })
    }

    /// `stringArray(forKey:)`: none unless every element is a string.
    pub fn strings(&self, key: &str) -> Option<Vec<String>> {
        let o = self.object(key)?;
        if !Self::is(o, class!(NSArray)) {
            return None;
        }
        // SAFETY: an NSArray; indices below its count.
        let n: usize = unsafe { msg_send![o, count] };
        (0..n)
            .map(|i| {
                let e: *mut AnyObject = unsafe { msg_send![o, objectAtIndex: i] };
                if Self::is(e, class!(NSString)) {
                    rust_string(e)
                } else {
                    None
                }
            })
            .collect()
    }

    /// A dictionary's whole-number values (`[String: Int]`), other entries skipped.
    pub fn int_map(&self, key: &str) -> HashMap<String, i64> {
        let mut out = HashMap::new();
        let Some(o) = self
            .object(key)
            .filter(|o| Self::is(*o, class!(NSDictionary)))
        else {
            return out;
        };
        // SAFETY: an NSDictionary; its keys array lives while we read it.
        unsafe {
            let keys: *mut AnyObject = msg_send![o, allKeys];
            let n: usize = msg_send![keys, count];
            for i in 0..n {
                let k: *mut AnyObject = msg_send![keys, objectAtIndex: i];
                let v: *mut AnyObject = msg_send![o, objectForKey: k];
                if !Self::is(k, class!(NSString))
                    || v.is_null()
                    || !Self::is(v, class!(NSNumber))
                    || Self::is_bool(v)
                {
                    continue;
                }
                let d: f64 = msg_send![v, doubleValue];
                if d.fract() != 0.0 || !d.is_finite() {
                    continue;
                }
                if let Some(k) = rust_string(k) {
                    out.insert(k, msg_send![v, longLongValue]);
                }
            }
        }
        out
    }

    /// `data(forKey:)`.
    pub fn data(&self, key: &str) -> Option<Vec<u8>> {
        let o = self.object(key)?;
        if !Self::is(o, class!(NSData)) {
            return None;
        }
        // SAFETY: an NSData; its bytes live while we copy them.
        unsafe {
            let n: usize = msg_send![o, length];
            let bytes: *const std::ffi::c_void = msg_send![o, bytes];
            Some(if n == 0 || bytes.is_null() {
                Vec::new()
            } else {
                std::slice::from_raw_parts(bytes.cast::<u8>(), n).to_vec()
            })
        }
    }

    pub fn set_data(&self, key: &str, value: &[u8]) {
        // SAFETY: NSData copies the bytes.
        let d: Retained<AnyObject> = unsafe {
            msg_send![class!(NSData), dataWithBytes: value.as_ptr().cast::<std::ffi::c_void>(), length: value.len()]
        };
        self.set(key, &d)
    }

    /// `dictionary(forKey:)?[entry]` when it is a stored boolean (`ModelMTPPreference.load`).
    pub fn bool_entry(&self, key: &str, entry: &str) -> Option<bool> {
        let o = self
            .object(key)
            .filter(|o| Self::is(*o, class!(NSDictionary)))?;
        // SAFETY: an NSDictionary.
        let v: *mut AnyObject = unsafe { msg_send![o, objectForKey: &*ns_string(entry)] };
        if v.is_null() || !Self::is(v, class!(NSNumber)) || !Self::is_bool(v) {
            return None;
        }
        Some(unsafe { msg_send![v, boolValue] })
    }

    /// Sets one boolean of a dictionary and keeps its other entries (`ModelMTPPreference.save`);
    /// a value that is not a dictionary is replaced, as `dictionary(forKey:) ?? [:]` does.
    pub fn set_bool_entry(&self, key: &str, entry: &str, value: bool) {
        // SAFETY: a mutable copy of a dictionary, or a new one.
        unsafe {
            let d: Retained<AnyObject> = match self
                .object(key)
                .filter(|o| Self::is(*o, class!(NSDictionary)))
            {
                Some(o) => msg_send![o, mutableCopy],
                None => msg_send![class!(NSMutableDictionary), dictionary],
            };
            let n: Retained<AnyObject> = msg_send![class!(NSNumber), numberWithBool: value];
            let _: () = msg_send![&*d, setObject: &*n, forKey: &*ns_string(entry)];
            self.set(key, &d)
        }
    }

    fn set(&self, key: &str, value: &AnyObject) {
        // SAFETY: a property-list value.
        let _: () = unsafe { msg_send![&*self.obj, setObject: value, forKey: &*ns_string(key)] };
    }

    pub fn set_string(&self, key: &str, value: &str) {
        self.set(key, &ns_string(value))
    }

    pub fn set_bool(&self, key: &str, value: bool) {
        let n: Retained<AnyObject> = unsafe { msg_send![class!(NSNumber), numberWithBool: value] };
        self.set(key, &n)
    }

    pub fn set_f64(&self, key: &str, value: f64) {
        let n: Retained<AnyObject> =
            unsafe { msg_send![class!(NSNumber), numberWithDouble: value] };
        self.set(key, &n)
    }

    pub fn set_strings(&self, key: &str, values: &[String]) {
        // SAFETY: a mutable array of strings.
        unsafe {
            let a: Retained<AnyObject> = msg_send![class!(NSMutableArray), array];
            for v in values {
                let _: () = msg_send![&*a, addObject: &*ns_string(v)];
            }
            self.set(key, &a)
        }
    }

    pub fn set_int_map(&self, key: &str, values: &HashMap<String, i64>) {
        // SAFETY: a mutable dictionary of string keys and numbers.
        unsafe {
            let d: Retained<AnyObject> = msg_send![class!(NSMutableDictionary), dictionary];
            for (k, v) in values {
                let n: Retained<AnyObject> = msg_send![class!(NSNumber), numberWithLongLong: *v];
                let _: () = msg_send![&*d, setObject: &*n, forKey: &*ns_string(k)];
            }
            self.set(key, &d)
        }
    }

    pub fn remove(&self, key: &str) {
        let _: () = unsafe { msg_send![&*self.obj, removeObjectForKey: &*ns_string(key)] };
    }

    /// Tests only: drops a disposable domain.
    #[cfg(test)]
    pub fn remove_domain(&self) {
        let _: () = unsafe {
            msg_send![&*self.obj, removePersistentDomainForName: &*ns_string(&self.domain)]
        };
        // cfprefsd keeps an empty file behind; only disposable test domains get here.
        assert!(self.domain.starts_with("io.mlxl3.rune."));
        let _: bool = unsafe { msg_send![&*self.obj, synchronize] };
        if let Some(home) = std::env::var_os("HOME") {
            let _ = std::fs::remove_file(
                std::path::Path::new(&home)
                    .join("Library/Preferences")
                    .join(format!("{}.plist", self.domain)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_round_trip_with_the_apps_types() {
        let d = Defaults::open(&format!(
            "io.mlxl3.rune.test.{}.defaults",
            std::process::id()
        ))
        .unwrap();
        d.set_string("s", "Français ✓");
        d.set_bool("b", true);
        d.set_f64("n", 17.0);
        d.set_strings("a", &["/x".into(), "/y é".into()]);
        d.set_int_map(
            "m",
            &HashMap::from([("Qwen".into(), 8192), ("LFM".into(), 0)]),
        );
        assert_eq!(d.string("s").as_deref(), Some("Français ✓"));
        assert_eq!((d.bool("b"), d.flag("b")), (Some(true), true));
        assert_eq!(d.number("n"), Some(17.0));
        // A boolean is not a number and a number is not a boolean (`CFBooleanGetTypeID`).
        assert_eq!((d.number("b"), d.bool("n")), (None, None));
        assert_eq!(d.string("n"), None);
        assert_eq!(d.strings("a"), Some(vec!["/x".into(), "/y é".into()]));
        assert_eq!(
            d.int_map("m"),
            HashMap::from([("Qwen".into(), 8192), ("LFM".into(), 0)])
        );
        d.remove("s");
        assert_eq!(
            (d.string("s"), d.bool("absent"), d.flag("absent")),
            (None, None, false)
        );
        d.set_data("d", b"[{\"k\":1}]");
        assert_eq!(d.data("d").as_deref(), Some(&b"[{\"k\":1}]"[..]));
        assert_eq!((d.data("s"), d.data("n")), (None, None));
        // A dictionary of booleans keeps its other entries, whatever their type.
        d.set_int_map("map", &HashMap::from([("other".into(), 3)]));
        d.set_bool_entry("map", "/m", true);
        d.set_bool_entry("map", "/n", false);
        assert_eq!(
            (
                d.bool_entry("map", "/m"),
                d.bool_entry("map", "/n"),
                d.bool_entry("map", "other")
            ),
            (Some(true), Some(false), None)
        );
        assert_eq!(d.int_map("map"), HashMap::from([("other".into(), 3)]));
        d.set_bool_entry("s2", "/m", true);
        assert_eq!(d.bool_entry("s2", "/m"), Some(true));
        d.remove_domain();
    }
}
