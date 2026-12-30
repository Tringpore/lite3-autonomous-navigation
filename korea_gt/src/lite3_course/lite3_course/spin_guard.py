"""A spin loop that outlives a bad message (21 Nov V50). No ROS import, so it is testable anywhere.

V50: cv_findings died on `RuntimeError: Unable to convert call argument to Python object` raised by
`take_message` inside rclpy.spin (a message that would not deserialise), and V46 / V1x printed
'sequence size exceeds remaining buffer'. One bad message ended the node: no findings for the rest of
the run. Here each spin_once is guarded: the error is logged (the first few, then every 50th) and the
loop goes on.

    executor = SingleThreadedExecutor(); executor.add_node(node)
    spin_guarded(lambda: executor.spin_once(timeout_sec=0.5), rclpy.ok, node.get_logger().error,
                 passthrough=(ExternalShutdownException,))
"""
import time

LOG_FIRST = 5          # errors logged one by one, then every LOG_EVERY-th
LOG_EVERY = 50


def spin_guarded(spin_once, ok, log, passthrough=(), name='node', pause_s=0.05, sleep=time.sleep):
    """Call spin_once() while ok(). An exception (other than KeyboardInterrupt / SystemExit, which
    always end it, and the `passthrough` types, re-raised) is logged and the loop goes on, after
    pause_s (no busy loop on an error that repeats). Returns the number of errors caught."""
    errors = 0
    while ok():
        try:
            spin_once()
        except passthrough:
            raise
        except Exception as e:                # (KeyboardInterrupt / SystemExit are not Exception)
            errors += 1
            if errors <= LOG_FIRST or errors % LOG_EVERY == 0:
                log(f'{name}: spin error {errors} ({type(e).__name__}: {e}); going on (21 Nov V50: '
                    'a message that does not deserialise must not end the node)')
            if pause_s > 0:
                sleep(pause_s)
    return errors
