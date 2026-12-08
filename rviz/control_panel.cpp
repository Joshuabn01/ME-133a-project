#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include <QLabel>
#include <QMetaObject>
#include <QPointer>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSlider>
#include <QTimer>
#include <QVBoxLayout>

#include <pluginlib/class_list_macros.hpp>
#include <rcl_interfaces/msg/parameter_event.hpp>
#include <rcl_interfaces/srv/set_parameters_atomically.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>

namespace me133a_project
{
class ControlPanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  explicit ControlPanel(QWidget * parent = nullptr) : Panel(parent)
  {
    auto * layout = new QVBoxLayout(this);
    scenario_ = new QLabel(tr("Waiting for the simulation"), this);
    layout->addWidget(scenario_);
    send_timer_ = new QTimer(this);
    send_timer_->setSingleShot(true);
    send_timer_->setInterval(120);
    connect(send_timer_, &QTimer::timeout, this, &ControlPanel::sendEdits);
    for (auto & row : rows_) {
      auto * name = new QLabel(tr(row.title), this);
      row.value = new QLabel(this);
      row.value->setWordWrap(true);
      row.slider = new QSlider(Qt::Horizontal, this);
      row.slider->setAccessibleName(tr(row.title));
      row.slider->setEnabled(false);
      layout->addWidget(name);
      layout->addWidget(row.slider);
      layout->addWidget(row.value);
      connect(row.slider, &QSlider::valueChanged, this, [this, &row](int tick) {
        row.edit = tick * row.step;
        row.value->setText(format(row, *row.edit));
        if (!row.slider->isSliderDown()) {
          send_timer_->start();
        }
      });
      connect(row.slider, &QSlider::sliderReleased, this, [this]() {send_timer_->start();});
    }
    restore_ = new QPushButton(tr("Restore defaults"), this);
    restore_->setEnabled(false);
    layout->addWidget(restore_);
    restart_ = new QPushButton(tr("Restart demo"), this);
    restart_->setEnabled(false);
    layout->addWidget(restart_);
    connect(restart_, &QPushButton::clicked, this, [this]() {
      restart_pending_ = true;
      setEnabled(false);
      sendEdits();
    });
    feedback_ = new QLabel(this);
    feedback_->setWordWrap(true);
    layout->addWidget(feedback_);
    layout->addStretch();
    connect(restore_, &QPushButton::clicked, this, [this]() {
      for (auto & row : rows_) {
        row.edit = std::string(row.key) == "spacecraft_mass" ? base_default_ : -1.;
      }
      sendEdits();
    });
  }

  void onInitialize() override
  {
    const auto abstraction = getDisplayContext()->getRosNodeAbstraction().lock();
    if (!abstraction) {
      feedback_->setText(tr("RViz ROS connection unavailable"));
      return;
    }
    const auto node = abstraction->get_raw_node();
    client_ = node->create_client<SetParameters>("/trajectory/set_parameters_atomically");
    restart_client_ = node->create_client<Restart>("/trajectory/restart");
    const QPointer<ControlPanel> panel(this);
    state_ = node->create_subscription<ControlState>(
      "/trajectory/control_state", rclcpp::QoS(1).transient_local(),
      [panel](ControlState::ConstSharedPtr state) {
        if (panel) {
          QMetaObject::invokeMethod(panel.data(), [panel, state]() {
            if (panel) {
              panel->showState(*state);
            }
          }, Qt::QueuedConnection);
        }
      });
  }

private:
  using SetParameters = rcl_interfaces::srv::SetParametersAtomically;
  using ControlState = rcl_interfaces::msg::ParameterEvent;
  using Restart = std_srvs::srv::Trigger;

  struct Row
  {
    const char * key;
    const char * title;
    const char * unit;
    double step;
    int digits;
    QSlider * slider = nullptr;
    QLabel * value = nullptr;
    std::optional<double> edit;
  };

  static QString format(const Row & row, double value)
  {
    return QStringLiteral("%1 %2").arg(value, 0, 'f', row.digits).arg(row.unit);
  }

  void showState(const ControlState & state)
  {
    std::map<std::string, rcl_interfaces::msg::ParameterValue> values;
    for (const auto & parameter : state.new_parameters) {
      values.emplace(parameter.name, parameter.value);
    }
    if (values.count("scenario") == 0) {
      return;
    }
    base_default_ = values.at("base_default").double_value;
    const auto scenario = QString::fromStdString(values.at("scenario").string_value);
    const bool complete = values.at("demo_complete").bool_value;
    scenario_->setText(complete ? tr("Demo complete") : tr("Scenario  %1").arg(scenario));
    restore_->setEnabled(true);
    restart_->setEnabled(true);
    for (auto & row : rows_) {
      const std::string key(row.key);
      row.slider->setEnabled(true);
      if (sending_ || row.edit || row.slider->isSliderDown()) {
        continue;
      }
      const double requested = values.at(key).double_value;
      const double active = values.at(key + ".active").double_value;
      const QSignalBlocker block(row.slider);
      row.slider->setRange(
        std::lround(values.at(key + ".min").double_value / row.step),
        std::lround(values.at(key + ".max").double_value / row.step));
      row.slider->setValue(std::lround(requested / row.step));
      row.value->setText(std::abs(requested - active) <= 1.e-9 ? format(row, active) :
        tr("%1 pending\n%2 active").arg(format(row, requested), format(row, active)));
    }
  }

  void sendEdits()
  {
    if (sending_) {
      return;
    }
    if (!client_ || !client_->service_is_ready()) {
      feedback_->setText(tr("Waiting for the parameter service"));
      send_timer_->start(500);
      return;
    }
    auto request = std::make_shared<SetParameters::Request>();
    for (auto & row : rows_) {
      if (row.edit) {
        request->parameters.push_back(rclcpp::Parameter(row.key, *row.edit).to_parameter_msg());
        row.edit.reset();
      }
    }
    if (request->parameters.empty()) {
      if (restart_pending_) {
        restart_pending_ = false;
        if (!restart_client_->service_is_ready()) {
          feedback_->setText(tr("Restart service unavailable"));
          setEnabled(true);
          return;
        }
        const QPointer<ControlPanel> panel(this);
        restart_client_->async_send_request(std::make_shared<Restart::Request>(),
          [panel](rclcpp::Client<Restart>::SharedFuture future) {
            const auto message = QString::fromStdString(future.get()->message);
            if (panel) {
              QMetaObject::invokeMethod(panel.data(), [panel, message]() {
                if (panel) {
                  panel->feedback_->setText(message);
                  panel->setEnabled(true);
                }
              }, Qt::QueuedConnection);
            }
          });
      }
      return;
    }
    sending_ = true;
    feedback_->setText(tr("Sending settings…"));
    const QPointer<ControlPanel> panel(this);
    client_->async_send_request(request, [panel](rclcpp::Client<SetParameters>::SharedFuture future) {
      if (panel) {
        const auto result = future.get()->result;
        QMetaObject::invokeMethod(panel.data(), [panel, result]() {
          if (panel) {
            panel->sending_ = false;
            if (!result.successful && panel->restart_pending_) {
              panel->restart_pending_ = false;
              panel->setEnabled(true);
            }
            panel->feedback_->setText(result.successful ?
              QString() : QString::fromStdString(result.reason));
            panel->send_timer_->start(120);
          }
        }, Qt::QueuedConnection);
      }
    });
  }

  std::array<Row, 4> rows_{{
    {"rod_mass_override", "Rod mass", "kg", .1, 1},
    {"rod_angular_speed_override", "Rod angular velocity", "rad/s", .0001, 4},
    {"rod_linear_speed_override", "Rod translational velocity", "m/s", .0001, 4},
    {"spacecraft_mass", "Spacecraft base mass", "kg", 1., 1},
  }};
  QTimer * send_timer_;
  QLabel * scenario_;
  QLabel * feedback_;
  QPushButton * restore_;
  QPushButton * restart_;
  bool restart_pending_ = false;
  rclcpp::Client<Restart>::SharedPtr restart_client_;
  rclcpp::Client<SetParameters>::SharedPtr client_;
  rclcpp::Subscription<ControlState>::SharedPtr state_;
  double base_default_ = 0.;
  bool sending_ = false;
};
}  // namespace me133a_project

PLUGINLIB_EXPORT_CLASS(me133a_project::ControlPanel, rviz_common::Panel)
#include "control_panel.moc"
