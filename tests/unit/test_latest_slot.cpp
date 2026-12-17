#include <bcv/capture/latest_slot.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <thread>

using bcv::LatestSlot;
using namespace std::chrono_literals;

TEST(LatestSlot, DeliversNewestAndCountsDrops) {
    LatestSlot<int> s;
    s.put(1);
    s.put(2);
    s.put(3);
    auto v = s.take(0ms);
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, 3);
    EXPECT_EQ(s.dropped(), 2u);
    EXPECT_FALSE(s.take(0ms).has_value());
}

TEST(LatestSlot, TakeTimesOutWhenEmpty) {
    LatestSlot<int> s;
    EXPECT_FALSE(s.take(5ms).has_value());
}

TEST(LatestSlot, CloseWakesWaiterAndRejectsPuts) {
    LatestSlot<int> s;
    std::thread t([&] {
        std::this_thread::sleep_for(10ms);
        s.close();
    });
    EXPECT_FALSE(s.take(5s).has_value());  // returns at close, not after 5 s
    t.join();
    s.put(4);
    EXPECT_FALSE(s.take(0ms).has_value());
    EXPECT_TRUE(s.closed());
}

TEST(LatestSlot, ConcurrentProducerConsumerSeesIncreasingValues) {
    LatestSlot<int> s;
    constexpr int kN = 20000;
    std::thread producer([&] {
        for (int i = 1; i <= kN; ++i) s.put(i);
        s.close();
    });
    int last = 0;
    bool increasing = true;
    while (true) {
        auto v = s.take(100ms);
        if (!v) {
            if (s.closed()) break;
            continue;
        }
        increasing = increasing && *v > last;
        last = *v;
    }
    producer.join();
    EXPECT_TRUE(increasing);
    EXPECT_GT(last, 0);
}

TEST(LatestSlot, BlockingPutNeverDrops) {
    LatestSlot<int> s;
    constexpr int kN = 5000;
    std::thread producer([&] {
        for (int i = 1; i <= kN; ++i) {
            if (!s.put_blocking(i)) break;
        }
        s.close();
    });
    int expected = 1;
    bool in_order = true;
    while (true) {
        auto v = s.take(100ms);
        if (!v) {
            if (s.closed()) break;
            continue;
        }
        in_order = in_order && *v == expected;
        ++expected;
    }
    producer.join();
    EXPECT_TRUE(in_order);
    EXPECT_EQ(expected - 1, kN);
    EXPECT_EQ(s.dropped(), 0u);
}

TEST(LatestSlot, BlockingPutReturnsFalseWhenClosed) {
    LatestSlot<int> s;
    s.put(1);
    std::thread closer([&] {
        std::this_thread::sleep_for(10ms);
        s.close();
    });
    EXPECT_FALSE(s.put_blocking(2));  // slot full until close
    closer.join();
}
