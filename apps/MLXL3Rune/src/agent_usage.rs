//! pi reports uncached input per request. Sum input for billing and the Lab,
//! but only the final request and its own output occupy the current context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub input: i64,
    pub cached: i64,
    pub output: i64,
}

impl Usage {
    pub fn from_counts(input: i64, cached: i64, output: i64) -> Option<Self> {
        if input < 0 || cached < 0 || output < 0 {
            return None;
        }
        input.checked_add(cached)?.checked_add(output)?;
        Some(Self {
            input,
            cached,
            output,
        })
    }

    pub fn add(self, other: Self) -> Option<Self> {
        Self::from_counts(
            self.input.checked_add(other.input)?,
            self.cached.checked_add(other.cached)?,
            self.output.checked_add(other.output)?,
        )
    }

    pub fn prompt(self) -> i64 {
        self.input + self.cached
    }
    pub fn context(self) -> i64 {
        self.prompt() + self.output
    }
}

#[cfg(kani)]
#[kani::proof]
fn usage_bounds() {
    let a: i64 = kani::any();
    let b: i64 = kani::any();
    let c: i64 = kani::any();
    let d: i64 = kani::any();
    let Some(first) = Usage::from_counts(a, b, c) else {
        return;
    };
    assert!(first.context() >= first.prompt() && first.prompt() >= b && b >= 0);
    let Some(next) = Usage::from_counts(d, b, c) else {
        return;
    };
    let total = first.add(next);
    kani::cover!(total.is_none());
    kani::cover!(total.is_some() && b > 0 && d > 0);
    if let Some(t) = total {
        assert_eq!(t.prompt(), first.prompt() + next.prompt());
        assert_eq!(t.context(), first.context() + next.context());
        assert_eq!(t.cached, b + b);
    }
}
