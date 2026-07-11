#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import tkinter as tk
import threading

class GegoGUI(Node):
    def __init__(self):
        super().__init__('gego_gui')
        self.pub = self.create_publisher(String, 'gego/voice_command', 10)
        self.get_logger().info("GEGO GUI Node started.")

    def publish_command(self, cmd):
        msg = String()
        msg.data = cmd
        self.pub.publish(msg)
        self.get_logger().info(f"Published command: {cmd}")

def run_gui(ros_node):
    root = tk.Tk()
    root.title("GEGO Operator Interface")
    root.geometry("400x200")
    
    tk.Label(root, text="Enter Command (or mock voice):", font=("Helvetica", 12)).pack(pady=10)
    
    cmd_entry = tk.Entry(root, width=40, font=("Helvetica", 12))
    cmd_entry.pack(pady=10)
    
    def on_submit():
        cmd = cmd_entry.get().strip()
        if cmd:
            ros_node.publish_command(cmd)
            cmd_entry.delete(0, tk.END)
            
    # Bind Enter key
    root.bind('<Return>', lambda event: on_submit())
            
    submit_btn = tk.Button(root, text="Send Command", command=on_submit, font=("Helvetica", 12), bg="lightblue")
    submit_btn.pack(pady=10)
    
    # Run the Tkinter event loop
    root.mainloop()
    
    # When GUI closes, shutdown ROS node
    rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = GegoGUI()
    
    # Run GUI in a separate thread so rclpy.spin doesn't block it
    gui_thread = threading.Thread(target=run_gui, args=(node,), daemon=True)
    gui_thread.start()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

if __name__ == '__main__':
    main()
